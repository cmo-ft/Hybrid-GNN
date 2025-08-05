import time
import torch
from torch import nn
import torchvision.transforms as transforms
import torch.optim as optim
import numpy as np
import torch.distributed as dist
from config import args
import math
import pandas as pd
import copy
import torch_geometric
import os
# constants
c = 0.2998
n_water = 1.35  # for pure water
c_n = c / n_water
costh = 1 / n_water
tanth = math.sqrt(1 - costh*costh) / costh
sinth = costh * tanth


def leastsq3DLineFitAccWithT(output, labels, extra):
    '''
    reference: https://blog.csdn.net/qwertyu_1234567/article/details/117918602
    '''
    extra = copy.deepcopy(extra.detach()).cpu()
    output = output.detach().cpu()
    labels = labels.detach().cpu()

    dis = np.sqrt((output.numpy()**2).sum(axis=1)).reshape(-1)
    output = output + extra.pos
    t = extra.x[:,1] / c - dis / c_n

    points = pd.DataFrame({'x':output[:,0], 'y':output[:,1], 'z':output[:,2], 't':t,
                           'id':extra.batch}).set_index('id', drop=True)
    # weight for each dom
    # # best:
    weight = torch.clamp(extra.weight, min=0, max=30)
    # weight = labels[:,7]
    # weight = torch.ones(len(labels))

    points['weight'] = weight.numpy()
    points['tt'] = points['t'] * points['t'] * points['weight']
    points['xt'] = points['x'] * points['t'] * points['weight']
    points['yt'] = points['y'] * points['t'] * points['weight']
    points['zt'] = points['z'] * points['t'] * points['weight']
    points['t'] = points['t'] * points['weight']
    points['x'] = points['x'] * points['weight']
    points['y'] = points['y'] * points['weight']
    points['z'] = points['z'] * points['weight']
    # points['n'] = 1

    # grouped = points.groupby('id').mean()
    grouped = points.groupby('id').sum()
    grouped = grouped.div(grouped.weight, axis=0)

    # Line fit k1, b2, k2, b2
    den = grouped.tt - grouped.t * grouped.t + 1e-12 # 公式分母. 防止其为0
    n1 = (grouped.xt - grouped.x * grouped.t) / den
    n2 = (grouped.yt - grouped.y * grouped.t) / den
    n3 = (grouped.zt - grouped.z * grouped.t) / den

    # Get nx,ny,nz
    grouped['nx'] = n1
    grouped['ny'] = n2
    grouped['nz'] = n3
    preds = torch.from_numpy(grouped[['nx','ny','nz']].to_numpy()).type(torch.float)
    preds = preds.to(device)
    return preds

def getLossAcc(criterion, output, labels, extra=None):
    if torch.isnan(output).sum():
        print("Error: there is nan in output")
    # normalize labels, un-normalize output
    to_pred = extra.inject.clone()
    pred_output = output.clone()

    # ndoms = extra.ptr.diff()
    # flag = (ndoms > 8)[extra.batch]
    # loss = ((criterion(pred_output, to_pred)) * (extra.weight*flag).view(-1,1)).sum()

    loss = ((criterion(pred_output, to_pred)) * (extra.weight).view(-1,1)).sum()
    loss = loss / extra.weight.sum() * len(output)

    # Acc
    output = leastsq3DLineFitAccWithT(output, labels, extra)

    truth_normed = labels[:,:3] / labels[:,:3].norm(dim=1).view(-1,1)
    output_normed = output[:,:3] / output[:,:3].norm(dim=1).view(-1,1)
    diff = ((output_normed - truth_normed) ** 2).sum(dim=1).clamp(0,4)
    acc = torch.arccos( 1 - 1./2 * (diff) ) / np.pi * 180
    return loss, acc, output_normed


device = args.device
def train_one_epoch(model, trainloader, criterion, optimizer, res):
    model.train()
    
    timeBegin = time.time()
    total_n_data, total_correct, total_loss = torch.tensor(0.).to(device),\
                        torch.tensor(0.).to(device), torch.tensor(0.).to(device)
    total_n_loss = 0
    for i, data in enumerate(trainloader, 0):
        # clear the gradients of all optimized variables
        optimizer.zero_grad()

        # Model output
        data = data.to(device)
        target = data.y
        output = model(data)
        
        # print(output,flush=True)
        loss, acc, _ = getLossAcc(criterion, output, target, extra=data)    
        # backward pass: compute gradient of the loss with respect to model parameters
        loss.backward()
        optimizer.step()

        total_n_loss += len(output)
        total_n_data += len(acc)
        total_correct += acc.sum().item()
        total_loss += loss.item()
        # temporarily set maximum training batch number 
        if i>3e2:
            break

    # record result
    if args.distributed:
        dist.barrier()
        for ary in [total_n_data, total_correct, total_loss]:   # collect data from all gpus
            dist.all_reduce(ary, op=dist.ReduceOp.SUM)      
    res['train_time'].append(time.time()-timeBegin)
    res['train_loss'].append(float(total_loss/total_n_loss))
    res['train_acc'].append(float(total_correct/total_n_data))
    

def test_one_epoch(model, testloader, criterion, res, check_output = False, save_new_graph_loc=None, save_new_graph_id=None):
    model.eval()
    timeBegin = time.time()
    # Record scores
    predLog = []
    outputLog = []
    new_graph = []

    total_n_data, total_correct, total_loss = 0, 0, 0
    total_n_loss = 0
    for i, data in enumerate(testloader, 0):
        data = data.to(device)
        target = data.y

        with torch.no_grad():
            output = model(data)        
            
            loss, acc, output_normed = getLossAcc(criterion, output, target, extra=data)     

            total_n_loss += len(output)
            total_n_data += len(acc)
            total_correct += acc.sum().item()
            total_loss += loss.item()

            ndoms = data.ptr.diff().view(-1,1)
            nhits = torch_geometric.nn.global_add_pool(data.nhits, data.batch).view(-1,1)

            predLog.append(torch.cat((target, output_normed, 
                        data.lep_energy.view(-1,1), ndoms, nhits, data.lep_vertex
                    ), 1).detach().cpu().numpy() )
            # predLog.append(torch.cat((data.direction, output_normed, 
            #             data.lep_energy.view(-1,1), ndoms, nhits, data.lep_vertex
            #         ), 1).detach().cpu().numpy() )
            outputLog.append(torch.cat((data.inject, output, data.batch.view(-1,1)), 1).detach().cpu().numpy() )
            # predLog.append(torch.cat((output, inputs[0][:,-1:]), 1).detach().cpu().numpy() )

            if (save_new_graph_loc is not None) and (save_new_graph_id is not None):
                dis = torch.sqrt((output**2).sum(dim=1)).reshape(-1)
                data.x[:, 1] = data.x[:, 1]  - dis / c_n * c
                data.x[:, 3:] = data.pos + output
                new_graph += (data.cpu().to_data_list())

    if check_output:
        # print(" labels: ", labels[0:5,:3]-labels[0:5,3:])
        print(" labels: ", data.inject[0:5])
        print(" output: ", output[0:5, :])
        print()

    # record result
    prediction = np.zeros((0,predLog[0].shape[1]))
    for s in predLog:
        prediction = np.concatenate( (prediction, s), 0)
    
    outputs = np.concatenate(outputLog, axis=0)

    del predLog, outputLog

    if (save_new_graph_loc is not None) and (save_new_graph_id is not None):
        if not os.path.exists(save_new_graph_loc):
            os.makedirs(save_new_graph_loc)
        torch.save(torch_geometric.data.Batch.from_data_list(new_graph), f"{save_new_graph_loc}/batch_{save_new_graph_id}.pt")

    res['test_time'].append(time.time()-timeBegin)
    res['test_loss'].append(float(total_loss/total_n_loss))
    res['test_acc'].append(float(total_correct/total_n_data))

    return prediction, outputs
