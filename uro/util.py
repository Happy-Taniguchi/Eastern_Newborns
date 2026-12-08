import os
import sys
import math
import time
import json
import numpy as np
import PySimpleGUI as sg
import requests
from tqdm import tqdm


nax = 6
move_time = 2

jKeys = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6']

pose_keys = ["X", "Y", "Z", "R1", "R2"]

servo_angle_keys = [f'J{i+1}-servo' for i in range(nax)]


# ==========================================================
# Vec2
# ==========================================================

class Vec2:

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __str__(self):
        return f'(x:{self.x:.1f} y:{self.y:.1f})'

    def len(self):
        return math.sqrt(
            self.x * self.x +
            self.y * self.y
        )

    def unit(self):

        l = self.len()

        assert(l != 0)

        return Vec2(
            self.x / l,
            self.y / l
        )

    def dot(self, v):

        return (
            self.x * v.x +
            self.y * v.y
        )

    def cross(self, v):

        return (
            self.x * v.y -
            self.y * v.x
        )

    def rot(self, t):

        cs = math.cos(t)
        sn = math.sin(t)

        return Vec2(
            self.x * cs - self.y * sn,
            self.x * sn + self.y * cs
        )

    def arctan2p(self):

        return arctan2p(
            self.y,
            self.x
        )

    def __rmul__(self, other):

        return Vec2(
            other * self.x,
            other * self.y
        )

    def __add__(self, other):

        return Vec2(
            self.x + other.x,
            self.y + other.y
        )

    def __sub__(self, other):

        return Vec2(
            self.x - other.x,
            self.y - other.y
        )


# ==========================================================
# Vec3
# ==========================================================

class Vec3:

    def __init__(self, x, y, z):

        self.x = x
        self.y = y
        self.z = z

    def __str__(self):

        return (
            f'(x:{self.x:.1f} '
            f'y:{self.y:.1f} '
            f'z:{self.z:.1f})'
        )

    def len(self):

        return math.sqrt(
            self.x * self.x +
            self.y * self.y +
            self.z * self.z
        )

    def unit(self):

        l = self.len()

        assert(l != 0)

        return Vec3(
            self.x / l,
            self.y / l,
            self.z / l
        )

    def dot(self, v):

        return (
            self.x * v.x +
            self.y * v.y +
            self.z * v.z
        )

    def cross(self, v):

        return Vec3(
            self.y * v.z - self.z * v.y,
            self.z * v.x - self.x * v.z,
            self.x * v.y - self.y * v.x
        )

    def __rmul__(self, other):

        return Vec3(
            other * self.x,
            other * self.y,
            other * self.z
        )

    def __add__(self, other):

        return Vec3(
            self.x + other.x,
            self.y + other.y,
            self.z + other.z
        )

    def __sub__(self, other):

        return Vec3(
            self.x - other.x,
            self.y - other.y,
            self.z - other.z
        )


# ==========================================================
# Move time
# ==========================================================

def get_move_time():

    return move_time


def set_move_time(t):

    global move_time

    old_move_time = move_time

    move_time = t

    return old_move_time


# ==========================================================
# Sleep
# ==========================================================

def sleep(sec):

    start_time = time.time()

    while time.time() - start_time < sec:

        yield


# ==========================================================
# Radian / Degree
# ==========================================================

def radian(d):

    if type(d) is list:

        return [
            x * math.pi / 180.0
            for x in d
        ]

    else:

        return d * math.pi / 180.0


def degree(t):

    if type(t) is list:

        return [
            x * 180.0 / math.pi
            for x in t
        ]

    else:

        return t * 180.0 / math.pi


# ==========================================================
# atan2
# ==========================================================

def arctan2p(y, x):

    rad = np.arctan2(
        y,
        x
    )

    if 0 <= rad:

        return rad

    else:

        return 2 * np.pi + rad


# ==========================================================
# NumPy -> JSON変換
# ==========================================================

def json_default(obj):
    """
    NumPy型をJSONで扱えるPython標準型へ変換する。

    対応:
        np.integer
        np.floating
        np.bool_
        np.ndarray
    """

    # ------------------------------------------------------
    # NumPy整数
    # ------------------------------------------------------

    if isinstance(
        obj,
        np.integer
    ):

        return int(obj)

    # ------------------------------------------------------
    # NumPy浮動小数
    #
    # np.float32
    # np.float64
    # など
    # ------------------------------------------------------

    if isinstance(
        obj,
        np.floating
    ):

        return float(obj)

    # ------------------------------------------------------
    # NumPy bool
    # ------------------------------------------------------

    if isinstance(
        obj,
        np.bool_
    ):

        return bool(obj)

    # ------------------------------------------------------
    # NumPy配列
    # ------------------------------------------------------

    if isinstance(
        obj,
        np.ndarray
    ):

        return obj.tolist()

    # ------------------------------------------------------
    # 対応していない型
    # ------------------------------------------------------

    raise TypeError(
        f'Object of type '
        f'{obj.__class__.__name__} '
        f'is not JSON serializable'
    )


# ==========================================================
# Write parameters
# ==========================================================

def write_params(params):

    with open(
        'data/arm.json',
        'w',
        encoding='utf-8'
    ) as f:

        json.dump(
            params,
            f,
            indent=4,
            default=json_default,
            ensure_ascii=False
        )


# ==========================================================
# Read parameters
# ==========================================================

def read_params():

    if not os.path.isfile(
        'data/arm.json'
    ):

        params = {

            "COM": "COM?",

            "camera-index": 0,

            "prev-servo": [
                90
            ] * 6,

            "servo-angle": [
                [1, 90]
            ] * 6,

            "marker-ids": [
                0,
                1,
                2,
                3,
                4
            ],

            "cameras": {}

        }

        write_params(
            params
        )

        print(
            'data/arm.json is created.'
        )

        sys.exit(0)

    with open(
        'data/arm.json',
        'r',
        encoding='utf-8'
    ) as f:

        params = json.load(f)

    return params


# ==========================================================
# Spin
# ==========================================================

def spin(
    label,
    key,
    val,
    min_val,
    max_val,
    bind_return_key=True
):

    return [

        sg.Text(
            label,
            size=(4, 1)
        ),

        sg.Spin(
            list(
                range(
                    min_val,
                    max_val + 1
                )
            ),

            initial_value=val,

            size=(5, 1),

            key=key,

            enable_events=(
                not bind_return_key
            ),

            bind_return_key=(
                bind_return_key
            )
        )

    ]


# ==========================================================
# Spin2
# ==========================================================

def spin2(
    label,
    key,
    val1,
    val2,
    min_val,
    max_val,
    bind_return_key=True
):

    return [

        sg.Text(
            label
        ),

        sg.Spin(
            list(
                range(
                    min_val,
                    max_val + 1
                )
            ),

            initial_value=int(
                val1
            ),

            size=(5, 1),

            key=key + '-servo',

            enable_events=(
                not bind_return_key
            ),

            bind_return_key=(
                bind_return_key
            )
        ),

        sg.Spin(
            list(
                range(
                    min_val,
                    max_val + 1
                )
            ),

            initial_value=int(
                val2
            ),

            size=(5, 1),

            key=key,

            enable_events=(
                not bind_return_key
            ),

            bind_return_key=(
                bind_return_key
            )
        )

    ]


# ==========================================================
# Pose
# ==========================================================

def get_pose(values):

    dst = [
        float(
            values[k]
        )
        for k in pose_keys
    ]

    dst[3] = radian(
        dst[3]
    )

    dst[4] = radian(
        dst[4]
    )

    return dst


def show_pose(
    window,
    pose
):

    for k, p in zip(
        ["X", "Y", "Z"],
        pose[:3]
    ):

        window[k].Update(
            int(
                round(p)
            )
        )

    for k, p in zip(
        ["R1", "R2"],
        pose[3:]
    ):

        window[k].Update(
            int(
                round(
                    degree(p)
                )
            )
        )


# ==========================================================
# Download file
# ==========================================================

def download_file(
    url,
    file_path
):
    """
    python - Progress Bar while download
    file over http with Requests.

    https://stackoverflow.com/questions/37573483/progress-bar-while-download-file-over-http-with-requests
    """

    response = requests.get(
        url,
        stream=True
    )

    total_size_in_bytes = int(
        response.headers.get(
            'content-length',
            0
        )
    )

    block_size = 1024

    progress_bar = tqdm(
        total=total_size_in_bytes,
        unit='iB',
        unit_scale=True
    )

    with open(
        file_path,
        'wb'
    ) as file:

        for data in response.iter_content(
            block_size
        ):

            progress_bar.update(
                len(data)
            )

            file.write(
                data
            )

    progress_bar.close()

    if (
        total_size_in_bytes != 0
        and
        progress_bar.n != total_size_in_bytes
    ):

        print(
            "ERROR, something went wrong"
        )
