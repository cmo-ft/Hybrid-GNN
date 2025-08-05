# trident packages
import os
import sys
from trident.mc_events import McEvent
from scipy.stats import linregress

# scipy packages
import numpy as np
from numpy import pi, power, sqrt, exp, log
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

# builtin packages
import time
import json
import multiprocessing
from pathlib import Path
import pickle
import argparse
import uproot
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, Bounds
import time

# set font
font = {"family": "serif", "weight": "normal", "size": 12}
plt.rc("font", **font)


parser = argparse.ArgumentParser()
parser.add_argument("--pmt_tts", type=float, default=3)
parser.add_argument("--sipm_jitter", type=float, default=0.1)
args = parser.parse_args()

# define your output directory
# dir_result = Path(f"/lustre/neutrino/iblake/hailing/track_reco//tts_{args.tts}")

# output directory path
dir_result = Path(
    f"./save/"
)
dir_result.mkdir(parents=True, exist_ok=True)

# data.root files after hdom simulation, read hits here
dir_detector = Path("/lustre/collider/mocen/project/hailing/data/muons/0.1-1TeV/batch6/data/")

# mc_events.json to read
dir_injector = Path(
    "/lustre/collider/mocen/project/hailing/data/muons/0.1-1TeV/batch6/data/"
)

# number of events in mc_events.json file / number of events we simulate (max. 1000)
batch_size_injector = 10000

# number of events in root.data files (max. 1000)
batch_size_detector = 10000
# batch_size_detector = 100

# number of root file (max. 100)
num_run_detector = 1


c = 0.299792458
n_group = 1.385  # group refractive index for sea water
n_phase = 1.35  # phase refractive index for sea water
c_n = c / n_group


# add position uncertainty
def move_position_gird(hits_input):
    # return hits_input
    dx, dy = 100, 100
    ix = (hits_input["x0"] - dx / 2) / dx
    ix = np.round(ix)
    x0 = ix * dx + dx / 2
    iy = (hits_input["y0"] - dy / 2) / dy
    iy = np.round(iy)
    y0 = iy * dy + dy / 2
    hits_input_ = hits_input.copy()
    hits_input_["x0"] = x0
    hits_input_["y0"] = y0
    return hits_input_


# Helper function
def pol2rect(theta: float, phi: float) -> np.ndarray:
    """
    Change from polar coordinates to rectangular coordinates
    """
    return np.array(
        [np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.cos(theta)]
    )


# Helper function
def rect2pol(nx: float, ny: float, nz: float) -> np.ndarray:
    """
    Change from rectangular coordinates to polar coordinates
    """
    theta = np.arccos(nz)
    phi = np.arctan2(ny, nx)
    return np.array([theta, phi])


# Helper function
def to_pol(paras) -> np.ndarray:
    paras_dir = rect2pol(*paras[-3:])
    paras = np.append(paras[0:3], paras_dir)
    return paras


def load_root(path_data_file: str, tree_name: str) -> pd.DataFrame:
    with uproot.open(path_data_file) as file:
        try:
            tree = file[tree_name]
        except uproot.KeyInFileError as e:
            print(e)
            return pd.DataFrame(columns=["DomId", "t0", "e0", "x0", "y0", "z0"])
        df = tree.arrays(library="pd")
    return df.droplevel(1)


def read_entry(data: pd.DataFrame, entry_id: int) -> pd.DataFrame:
    print("pre-locate!")
    try:
        df = data.loc[entry_id]
        if len(df) > 0 and isinstance(df, pd.DataFrame):
            df.set_index("DomId", inplace=True)
            print("set index!")
            df.index = df.index.astype("int32")
            df.sort_values("t0")
            return df
        else:
            return pd.DataFrame(columns=["DomId", "t0", "e0", "x0", "y0", "z0"])
    except:
        pass


# apply qe
def apply_qe(hits, tree_name: str):
    trident_ana_base_dir = '/lustre/collider/mocen/project/hailing/'
    if tree_name == "PmtHit":
        qe_file = trident_ana_base_dir + "trident-analysis-py/trident/data/PMT_QE.csv"
    elif tree_name == "SipmHit":
        qe_file = trident_ana_base_dir + "trident-analysis-py/trident/data/SiPM_PDE.csv"
    qe_data = pd.read_csv(qe_file)
    qe_data.sort_values("wl", inplace=True)
    cs = CubicSpline(qe_data["wl"], qe_data["qe"] / 100)
    wl = (1240 / hits["e0"]).to_numpy()
    qe_fit = cs(wl)
    rnd = np.random.random(len(qe_fit))
    mask = rnd < qe_fit
    data_qe = hits.loc[mask]
    return data_qe


# merge hits on same DOM
def data_merge(hits, method: str):
    """
    Merge hits in the same DOM according to method.
    """
    if method == "all":
        data_merge = hits.copy()
        index_counts = data_merge.index.value_counts()
        data_merge["n"] = data_merge.index.map(index_counts)

        data_merge["n"].fillna(1, inplace=True)

    else:
        data_merge = getattr(hits.groupby("DomId"), method)()
        data_merge["n"] = hits.index.value_counts()
    return data_merge


# add tts
def time_spread(hits, time_sig):
    t0 = hits["t0"].to_numpy()
    hit_new = hits.copy()
    hit_new["t0"] = t0 + np.random.normal(0.0, time_sig, len(t0))
    return hit_new


# calculate distance and residual time
def get_residual(hits_data: np.ndarray, track_paras: np.ndarray) -> np.ndarray:
    """
    This method do the following calculations:
    - the distances from the photon hits to the track,
    - the geometric photon arrival time and the residual time.

    Parameter
    ---------
    `hits_data: np.ndarray`
        The data of hits that contains [x0, y0, z0, t0]

    `track_paras: np.ndarray`
        The simulation-true or reconstructed parameters of track.
        It contains [x0, y0, z0, nx, ny, nz]

    Return
    ------
    `residuals: np.ndarray`
        The array that contain [distance, geometry_time, residual_time].
    """
    hits_data = hits_data[["x0", "y0", "z0", "t0"]].to_numpy().transpose()
    pmt_radius = 0.200  # * This is not good writing
    [x0, y0, z0, nx, ny, nz] = track_paras
    rx = hits_data[0] - x0
    ry = hits_data[1] - y0
    rz = hits_data[2] - z0
    r_len = np.power(rx * rx + ry * ry + rz * rz, 0.5)
    l_len = rx * nx + ry * ny + rz * nz
    distance = np.power(np.clip(r_len * r_len - l_len * l_len, 0, 1e8), 0.5)
    time_geometry = (
        l_len / c
        + distance / c * (n_group * n_phase - 1) / np.sqrt(n_phase**2 - 1)
        - pmt_radius / c_n
    )
    time_residual = hits_data[3] - time_geometry
    result = np.array([distance, time_geometry, time_residual])
    return result


#
def get_open_angle(dir1: np.ndarray, dir2: np.ndarray) -> float:
    """
    Calculate the intersection angle of the two directions.

    Parameter
    ---------
    `dir1: np.ndarray`
        The one direction, it can be in form of [theta, phi] or [nx, ny, nz].

    `dir2: np.ndarray`
        The other direction.

    Return
    ------
    `open_angle: float`
        The intersection angle in units of **minute**
    """
    if len(dir1) == 2:
        dir1 = pol2rect(*dir1)
        dir2 = pol2rect(*dir2)
    dir1 = dir1 / np.linalg.norm(dir1)
    dir2 = dir2 / np.linalg.norm(dir2)
    costh = dir1.dot(dir2)
    if np.abs(costh - 1) < 1e-5:
        dir_d = dir1 - dir2
        delta = np.linalg.norm(dir_d)
    elif costh <= 1.0:
        delta = np.arccos(costh)
    else:
        print("Warning: costh > 1.0 + 1e-5")
        dir_d = dir1 - dir2
        delta = np.linalg.norm(dir_d)
    return delta * 180 / np.pi


# return angle error
def angle_error(paras, track) -> float:
    error = get_open_angle(paras[3:6], track[3:6])
    return error


# Line Fit
def LineFit_guess(hits_data):
    # select data
    df = hits_data[["x0", "y0", "z0", "t0"]]
    result = linregress(df["t0"], df["x0"])
    [x0, vx] = [result.intercept, result.slope]
    result = linregress(df["t0"], df["y0"])
    [y0, vy] = [result.intercept, result.slope]
    result = linregress(df["t0"], df["z0"])
    [z0, vz] = [result.intercept, result.slope]
    pos = np.array([x0, y0, z0])
    dir = np.array([vx, vy, vz])
    dir /= np.linalg.norm(dir)
    track_guess = np.append(pos, dir)
    return track_guess


def pdf(
    time: np.ndarray, distance: np.ndarray, pdf_type: str, num: np.ndarray
) -> np.ndarray:
    if pdf_type == "Estimator":
        time_resolution = 20  # the time resolution in estimator stage is ~10ns
        time_resolved = time / time_resolution
        rst_time = 2 - 2 * np.sqrt(time_resolved * time_resolved / 2 + 1)
        distance_resolution = 50
        distance_center = 20
        distance_resolved = (distance - distance_center) / distance_resolution
        rst_distance = 2 - 2 * np.sqrt(distance_resolved * distance_resolved / 2 + 1)
        time_weight = 0.5
        rst = time_weight * rst_time + (1 - time_weight) * rst_distance
        return rst
    if pdf_type == "sea_water_new":
        mean = 0.0199 * 5 * np.sqrt(distance) - 0.114
        tau = 0.0669 * 5 * np.sqrt(distance) + 0.328
        alpha = 0.0127 * 5 * np.sqrt(distance) + 0.538
        time_ = (time - mean) / tau
        time_ = np.clip(time_, -20, 40)
        t_sk = alpha * time_
        rst = 2 / (exp(-t_sk) + 1) / (pi * tau * (time_ * time_ + 1))
        log_likeli = log(rst)
        log_likeli_per_dom = log(rst) / num
        return log_likeli_per_dom
        # return log_likeli


def likelihood(paras_pol: np.ndarray, hits_data, pdf_type, num: np.ndarray) -> float:
    """
    Get the minus of the sum of log(likelihood)
    """
    paras_rect = np.append(paras_pol[:3], pol2rect(*paras_pol[-2:]))
    [distance, _, time_res] = get_residual(hits_data, paras_rect)
    likeli = pdf(time_res, distance, pdf_type, num)
    minus_likeli_sum_per_dof = -likeli.sum() / len(distance)
    return minus_likeli_sum_per_dof


def reconstruct(hits_data, track_input, pdf_type, num):
    # prepare the first guess parameters
    paras_init = to_pol(track_input)
    result = minimize(
        fun=likelihood,
        x0=paras_init,
        args=(hits_data, pdf_type, num),
        method="Powell",
        options={"xtol": 1e-6, "ftol": 1e-6, "maxfev": 10000},
    )
    dir = pol2rect(*result["x"][3:5])
    pos = result["x"][0:3]
    track_rec = np.append(pos, dir)
    return track_rec


def read_hdom_hits(data, data_sipm, entry_id: int, with_sipm=False):
    sigma_pmt = args.pmt_tts / (2 * np.sqrt(2 * np.log(2)))
    sigma_sipm = args.sipm_jitter / (2 * np.sqrt(2 * np.log(2)))
    # pmt_hits = load_root(file_data, "PmtHit")
    print(entry_id)
    pmt_hits = read_entry(data, entry_id)
    if pmt_hits is None:
        return None, None, 0, 0
    # pmt_hits = move_position_gird(pmt_hits)
    pmt_hits = apply_qe(pmt_hits, "PmtHit")  # sampling QE

    pmt_hits = time_spread(pmt_hits, sigma_pmt)  # apply pmt tts
    n_pmt_hit = len(pmt_hits)
    if n_pmt_hit == 0:
        return None, None, 0, 0
    pmt_hits_merge = data_merge(pmt_hits, "min")  # select first hits

    sipm_hits = read_entry(data_sipm, entry_id)
    if type(sipm_hits)!=type(None):
        # sipm_hits = data_reader(file_data, "SipmHit", entry_id)
        # sipm_hits = move_position_gird(sipm_hits)
        sipm_hits = apply_qe(sipm_hits, "SipmHit")  # sampling QE
        sipm_hits = time_spread(sipm_hits, sigma_sipm)  # apply pmt tts
        # sipm_hits_merge = data_merge(sipm_hits, "median")
        hdom_hit_tot = pd.concat([pmt_hits, sipm_hits])
        hdom_hit_merge = data_merge(hdom_hit_tot, "min")
    else:
        hdom_hit_tot = pmt_hits
        hdom_hit_merge = pmt_hits_merge
    npe = len(hdom_hit_tot)
    n_pmt_hit = len(pmt_hits)
    ndom = len(hdom_hit_merge)
    if n_pmt_hit <= 15 or ndom <= 1:
        return None, None, npe, ndom
    return hdom_hit_tot, hdom_hit_merge, npe, ndom


def reconstruct_over_root_file(i_root_file):
    file_data = dir_detector / f"data.root"
    data_iroot = load_root(file_data, "PmtHit")
    data_sipm = load_root(file_data, "SipmHit")
    if not file_data.is_file():
        print(f"No such file {file_data}")
        return
    i_json_file = int(i_root_file / (batch_size_injector / batch_size_detector))
    file_events = dir_injector / f"mc_events.json"

    # * initialize data containers
    columns_with_dtype = {
        "event_id": int,
        "weight": float,
        "energy_nu": float,
        "has_mu": bool,
        "energy_mu": float,
        "energy_dep": float,
        "npe": int,
        "ndom": int,
        "rec_error": float,
        "true_error": float,
        "kine_error": float,
        "esti_error": float,
        "mean_dist_rec": float,
        "mean_dist_est": float,
        "time": float,
    }
    df_result = pd.DataFrame(
        data=np.zeros((batch_size_detector, len(columns_with_dtype))),
        index=np.arange(batch_size_detector),
        columns=columns_with_dtype.keys(),
    )
    df_result = df_result.astype(columns_with_dtype)

    # * load mc_events
    with open(file_events) as f:
        json_events = json.load(f)

    # * read hits and reconstruct direction
    return_res = []
    time_prev = time.time()
    for entry_id in range(batch_size_detector):
        # record event information
        event_id = i_root_file * batch_size_detector + entry_id
        if (entry_id % 100) == 0 and entry_id > 0:
            time_now = time.time()
            time_elapse = time_now - time_prev
            time_prev = time_now
            print(
                f"Processing event idx {event_id:d}, speed: {time_elapse/60:.2f} min / 100 events",
                flush=True,
            )
        i_json_idx = event_id - i_json_file * batch_size_injector
        event = McEvent.from_dict(json_events[i_json_idx])

        track_neutrino = event.get_track_muon()
        df_result.loc[entry_id, "event_id"] = event.event_id
        df_result.loc[entry_id, "weight"] = event.weight_total
        df_result.loc[entry_id, "energy_dep"] = event.get_energy_at_detector()

        # read track
        track_muon = event.get_track_muon()
        if track_muon:
            df_result.loc[entry_id, "has_mu"] = True
            df_result.loc[entry_id, "energy_mu"] = track_muon.energy
        else:
            df_result.loc[entry_id, "has_mu"] = False
            continue
        print(track_muon.paras[3:])

        # read hits and do reconstruction
        hdom_hit_tot, hdom_hits_merge, npe, ndom = read_hdom_hits(
            data_iroot, data_sipm, entry_id, track_muon
        )

        df_result.loc[entry_id, "npe"] = npe
        df_result.loc[entry_id, "ndom"] = ndom
        if hdom_hits_merge is None:
            continue

        num = hdom_hits_merge["n"].to_numpy()
        t_start = time.time()

        # use line fit to get a first guess as the initial paramater of numerical optimization
        track_guess = LineFit_guess(hdom_hit_tot)

        # use estimator to further refine guess result
        track_estimator = reconstruct(hdom_hits_merge, track_guess, "Estimator", num)

        track_rec = reconstruct(hdom_hits_merge, track_estimator, "sea_water_new", num)

        total_time = time.time() - t_start
        angle_err_guess = angle_error(track_guess, track_muon.paras)
        angle_err_estimator = angle_error(track_estimator, track_muon.paras)
        angle_err_muon = angle_error(track_rec, track_muon.paras)
        angle_err_neutrino = angle_error(track_rec, track_neutrino.paras)
        angle_kine = angle_error(track_neutrino.paras, track_muon.paras)
        df_result.loc[entry_id, "rec_error"] = angle_err_muon
        df_result.loc[entry_id, "true_error"] = angle_err_neutrino
        df_result.loc[entry_id, "esti_error"] = angle_err_estimator
        df_result.loc[entry_id, "kine_error"] = angle_kine
        df_result.loc[entry_id, "time"] = total_time
        return_res.append(angle_err_muon)

        print(f"angular error: {angle_err_muon}, time: {total_time}", flush=True)

        dom_track_dist_rec = get_residual(hdom_hits_merge, track_rec)[0]
        dom_track_dist_est = get_residual(hdom_hits_merge, track_estimator)[0]
        df_result.loc[entry_id, "mean_dist_rec"] = (
            dom_track_dist_rec * num
        ).mean() / num.sum()
        df_result.loc[entry_id, "mean_dist_est"] = (
            dom_track_dist_est * num
        ).mean() / num.sum()

    df_result.to_pickle(dir_result / f"rec_result_{i_root_file}.dat")
    print(f'Success events: {len(df_result.loc[df_result.rec_error>0])}/{len(df_result)}={len(df_result.loc[df_result.rec_error>0])/len(df_result)}')
    tmp = df_result.loc[df_result.rec_error>0]
    print(f'Time median: {tmp.time.median()}, mean: {tmp.time.mean()}, std: {tmp.time.std()}')

    return np.array(return_res)


def pack_reconstruction_result():
    df_result_ = []
    for i in range(0, num_run_detector):
        file_data = dir_result / f"rec_result_{i}.dat"
        if not file_data.is_file():
            continue
        df_result_.append(pd.read_pickle(file_data))
        file_data.unlink()
    df_result = pd.concat(df_result_, ignore_index=True)
    df_result.to_pickle(dir_result / f"rec_result.dat")


def do_reconstruct(num_process):
    if num_process:
        pool = multiprocessing.Pool(processes=num_process)
        pool.map(reconstruct_over_root_file, list(range(0, num_run_detector)))
        pool.close()
        pool.join()
    else:
        for i in range(num_run_detector):
            reconstruct_over_root_file(i)
    pack_reconstruction_result()


do_reconstruct(False)
