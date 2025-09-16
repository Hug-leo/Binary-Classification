import matplotlib.pyplot as plt
import random

class Perceptron:
    def __init__(self, instance_variable=None):
        self.instance_variable = instance_variable  # not used

    @staticmethod
    def get_random_point(xr, yr, xb, yb):
        if random.choice([True, False]): 
            idx = random.randint(0, len(xr)-1)
            return [xr[idx], yr[idx]], True
        else: 
            idx = random.randint(0, len(xb)-1)
            return [xb[idx], yb[idx]], False

    @staticmethod
    def draw_graph(xr, yr, xb, yb, w,
                   title="Graph", x_label="X1-axis", y_label="X2-axis",
                   styler="ro", styleb="bs"):
        plt.cla()
        plt.plot(xr, yr, styler, label="Red (+)")
        plt.plot(xb, yb, styleb, label="Blue (-)")

        x1 = list(range(0, 11))
        if w[2] != 0:
            x2 = [-(w[1]/w[2])*i - (w[0]/w[2]) for i in x1]
            plt.plot(x1, x2, 'g-', label="Boundary")
        else:
            if w[1] != 0:
                xv = -w[0]/w[1]
                plt.axvline(x=xv, color='g', linestyle='-')  # fixed

        plt.title(title)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.grid(True)
        plt.legend(loc="best")
        plt.pause(0.2)

    @staticmethod
    def all_classified(xr, yr, xb, yb, w):
        ok_red  = all((w[2]*yr[i] + w[1]*xr[i] + w[0]) >= 0 for i in range(len(xr)))
        ok_blue = all((w[2]*yb[i] + w[1]*xb[i] + w[0]) <  0 for i in range(len(xb)))
        return ok_red and ok_blue


# ---- data ----
xr = [1, 4, 5, 2, 6, 7, 9, 4, 1, 3]
yr = [6, 7, 8, 9, 10, 9, 8, 9, 10, 11]

xb = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
yb = [-1, 0, 1, 2, 3, 2, 1, 0, -1, -2]

w  = [1, -1, -2]   # [w0, w1, w2]
max_iter = 1000

plt.ion()
plt.figure(figsize=(6, 6))
iteration = 0

while True:
    iteration += 1

    point, is_red = Perceptron.get_random_point(xr, yr, xb, yb)
    val = w[2]*point[1] + w[1]*point[0] + w[0]

    if is_red and (val < 0):
        w = [w[0] + 1, w[1] + point[0], w[2] + point[1]]
    elif (not is_red) and (val >= 0):
        w = [w[0] - 1, w[1] - point[0], w[2] - point[1]]

    Perceptron.draw_graph(
        xr, yr, xb, yb, w,
        title=f"Perceptron — iter {iteration}",
        x_label="X1", y_label="X2",
        styler="ro", styleb="bs"
    )

    if Perceptron.all_classified(xr, yr, xb, yb, w):
        break
    if iteration >= max_iter:
        break

plt.ioff()
plt.show()
