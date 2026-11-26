"""Compare the saved Engee trajectory with the independently computed RK4 data."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
reference = np.genfromtxt(root / 'engee/rollout.csv', delimiter=',', names=True)
engee = np.genfromtxt(root / 'results/engee_pendulum_output.csv', delimiter=',', names=True)
assert np.all(np.diff(engee['time']) > 0)
assert engee['time'][0] <= reference['time'][0] and engee['time'][-1] >= reference['time'][-1]
angle = np.interp(reference['time'], engee['time'], engee['theta']) - reference['theta']
angle = (angle + np.pi) % (2 * np.pi) - np.pi
velocity = np.interp(reference['time'], engee['time'], engee['omega']) - reference['omega']
angle_error = float(np.max(np.abs(angle)))
velocity_error = float(np.max(np.abs(velocity)))
print(f'max angle error: {angle_error:.9g} rad')
print(f'max velocity error: {velocity_error:.9g} rad/s')
assert angle_error < 1e-5 and velocity_error < 5e-5
