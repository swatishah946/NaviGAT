"""Turn raw phone readings into one small feature vector per sensor per second.

Used by BOTH training and the web service, so the two can never disagree.
Only needs numpy. Every feature uses the current second or the past, never the future.
"""
import numpy as np

SENSORS = ["wifi", "imu", "mag"]
IMU_COLS = ["gx", "gy", "gz", "ax", "ay", "az", "mx", "my", "mz"]
IMU_DIM, MAG_DIM = 6, 6
WIFI_FLOOR = -100.0          # dBm; "not heard" is treated as this weak
MAX_AGE = 30.0               # seconds; cap for "how old is this Wi-Fi scan"


def wifi_vector(rssi, age_s):
    """rssi: dBm per access point, NaN where not heard. Returns strengths in 0..1 + scan age + share heard."""
    heard = ~np.isnan(rssi)
    strength = np.where(heard, np.clip((np.nan_to_num(rssi, nan=WIFI_FLOOR) - WIFI_FLOOR) / 100.0, 0, 1), 0.0)
    extra = [min(age_s, MAX_AGE) / MAX_AGE, heard.mean()]
    return np.concatenate([strength, extra]).astype(np.float32)


def motion_vectors(block):
    """block: (rows, 9) gyro, accelerometer, magnetometer for ONE second.

    The phone can be held at any angle, so we first find 'up' from gravity and
    describe everything relative to it.
    """
    gyr, acc, mag = block[:, 0:3], block[:, 3:6], block[:, 6:9]
    g = acc.mean(0)
    g_norm = np.linalg.norm(g) + 1e-6
    up = g / g_norm

    vert = acc @ up - g_norm                         # up/down bounce = walking
    horiz = np.linalg.norm(acc - np.outer(acc @ up, up), axis=1)
    armed = np.where(vert > 0.6, 1, np.where(vert < -0.6, -1, 0))
    armed = armed[armed != 0]
    steps = float(np.sum((armed[1:] == 1) & (armed[:-1] == -1)))   # low -> high swings
    turn = float((gyr @ up).mean())                  # radians turned this second
    imu = [vert.std(), horiz.std(), g_norm - 9.81, steps, turn, np.linalg.norm(gyr, axis=1).std()]

    m = mag.mean(0)
    m_up = float(m @ up)
    m_flat = m - m_up * up
    fwd = np.array([0.0, 1.0, 0.0]) - up[1] * up     # phone's top edge, flattened to horizontal
    fwd /= np.linalg.norm(fwd) + 1e-6
    side = np.cross(fwd, up)
    c, s = float(m_flat @ fwd), float(m_flat @ side)
    r = np.hypot(c, s) + 1e-6
    magv = [m_up / 50, r / 50, np.linalg.norm(m) / 50, np.linalg.norm(mag, axis=1).std() / 10, c / r, s / r]
    return np.array(imu, np.float32), np.array(magv, np.float32)
