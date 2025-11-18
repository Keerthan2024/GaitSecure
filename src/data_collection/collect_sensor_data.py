"""
collect_sensor_data.py (simulator)
Generates simulated accelerometer and gyroscope CSVs with timestamps.
"""
import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

USER_ID = input("Enter user id (e.g., user1): ") or "user1"
DURATION = 10          # seconds
SAMPLE_RATE = 50       # samples per second
OUT = os.path.join("..","..","dataset","sensor_data")
os.makedirs(OUT, exist_ok=True)

t = np.linspace(0, DURATION, int(DURATION*SAMPLE_RATE))
start = datetime.now()
timestamps = [(start + timedelta(seconds=float(s))).isoformat() for s in t]

def gen(freq=1.8, noise=0.05):
    return np.sin(2*np.pi*freq*t) + np.random.normal(0, noise, len(t))

accel_x = gen(1.8); accel_y = gen(1.7); accel_z = gen(2.0) + 9.8*np.ones_like(t) # gravity-like z
gyro_x  = gen(1.5); gyro_y  = gen(1.6); gyro_z  = gen(1.4)

accel_df = pd.DataFrame({
    "timestamp": timestamps,
    "accel_x": accel_x,
    "accel_y": accel_y,
    "accel_z": accel_z
})
gyro_df = pd.DataFrame({
    "timestamp": timestamps,
    "gyro_x": gyro_x,
    "gyro_y": gyro_y,
    "gyro_z": gyro_z
})

accel_df.to_csv(os.path.join(OUT, f"{USER_ID}_accel.csv"), index=False)
gyro_df.to_csv(os.path.join(OUT, f"{USER_ID}_gyro.csv"), index=False)
print("✅ Simulated sensor CSVs written to", OUT)
