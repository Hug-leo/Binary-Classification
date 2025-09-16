from mpl_toolkits.mplot3d import Axes3D 
import matplotlib.pyplot as plt
import numpy as np
import random

def get_random_point(xr, yr, zr, xb, yb, zb):
    if random.choice([True, False]): 
        idx = random.randint(0, len(xr)-1)
        return [xr[idx], yr[idx], zr[idx]], True
    else: 
        idx = random.randint(0, len(xb)-1)
        return [xb[idx], yb[idx], zb[idx]], False

def all_classified(xr, yr, zr, xb, yb, zb, w):
    
    ok_red  = all((w[0] + w[1]*xr[i] + w[2]*yr[i] + w[3]*zr[i]) >= 0 for i in range(len(xr)))
    ok_blue = all((w[0] + w[1]*xb[i] + w[2]*yb[i] + w[3]*zb[i]) <  0 for i in range(len(xb)))
    return ok_red and ok_blue

xr = [1, 2, 3, 4, 5]
yr = [2, 3, 4, 5, 6]
zr = [5, 6, 7, 8, 9]

xb = [1, 2, 3, 4, 5]
yb = [2, 3, 4, 5, 6]
zb = [1, 2, 3, 4, 5]   

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.scatter(xr, yr, zr, c='r', marker='o')
ax.scatter(xb, yb, zb, c='b', marker='^')

xmin = min(min(xr), min(xb)) - 1
xmax = max(max(xr), max(xb)) + 1
ymin = min(min(yr), min(yb)) - 1
ymax = max(max(yr), max(yb)) + 1
zmin = min(min(zr), min(zb)) - 1
zmax = max(max(zr), max(zb)) + 1
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_zlim(zmin, zmax)

ax.set_xlabel('X1 Label')
ax.set_ylabel('X2 Label')
ax.set_zlabel('X3 Label')
ax.legend(loc='upper left')

w = [1, 2, -1, -10] 
max_iter = 1000
iteration = 0

gx = np.linspace(xmin, xmax, 50)
gy = np.linspace(ymin, ymax, 50)
GX, GY = np.meshgrid(gx, gy)

def plane_z_from_w(w, X, Y):
    if abs(w[3]) < 1e-12:
        return None
    return (-w[0] - w[1]*X - w[2]*Y) / w[3]

Z = plane_z_from_w(w, GX, GY)
surf = None
if Z is not None:
    surf = ax.plot_surface(GX, GY, Z, alpha=0.5, cmap='viridis')

plt.ion()

while True:
    iteration += 1

    point, is_red = get_random_point(xr, yr, zr, xb, yb, zb)

    val = w[0] + w[1]*point[0] + w[2]*point[1] + w[3]*point[2]

    if is_red and (val < 0):
        w = [w[0] + 1, w[1] + point[0], w[2] + point[1], w[3] + point[2]]
    elif (not is_red) and (val >= 0):
        w = [w[0] - 1, w[1] - point[0], w[2] - point[1], w[3] - point[2]]

    if surf is not None:
        surf.remove()
        surf = None
    Z = plane_z_from_w(w, GX, GY)
    if Z is not None:
        surf = ax.plot_surface(GX, GY, Z, alpha=0.5, cmap='viridis')

    plt.title(f"Perceptron in 3D — iter {iteration} | w = {w}")
    plt.pause(0.2)

    if all_classified(xr, yr, zr, xb, yb, zb, w):
        break
    if iteration >= max_iter:
        break

plt.ioff()
plt.show()
