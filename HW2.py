import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def fit_linear_svm(xr, yr, xb, yb, C=1e3):

    Xr = np.column_stack([xr, yr])
    Xb = np.column_stack([xb, yb])
    X = np.vstack([Xr, Xb])

    y = np.hstack([np.ones(len(xr)), -np.ones(len(xb))])

    clf = SVC(kernel="linear", C=C)
    clf.fit(X, y)

    w1, w2 = clf.coef_[0]
    b = clf.intercept_[0]
    w = [b, w1, w2]

    margin = 1.0 / np.linalg.norm([w1, w2])

    sv = clf.support_vectors_
    sv_idx = clf.support_ 
    return w, margin, (sv[:,0], sv[:,1]), sv_idx, clf

def draw_svm(xr, yr, xb, yb, w, margin, sv,
             title="SVM — Max-margin separator",
             styler="ro", styleb="bs"):
    plt.figure(figsize=(6, 6))
    plt.plot(xr, yr, styler, label="Red (+1)")
    plt.plot(xb, yb, styleb, label="Blue (−1)")

    b, w1, w2 = w

    if abs(w2) < 1e-12:

        x0  = -b / w1
        x_p = -(b - 1.0) / w1
        x_n = -(b + 1.0) / w1
        plt.axvline(x=x0,  linestyle='-',  label="Boundary")
        plt.axvline(x=x_p, linestyle='--', label="+1 margin")
        plt.axvline(x=x_n, linestyle='--', label="-1 margin")
    else:

        xs = np.linspace(min(xr+xb)-1, max(xr+xb)+1, 200)
        y0   = -(w1/w2)*xs - (b/w2)
        ypos = -(w1/w2)*xs - ((b - 1.0)/w2)
        yneg = -(w1/w2)*xs - ((b + 1.0)/w2)
        plt.plot(xs, y0,  'g-',  label="Boundary")
        plt.plot(xs, ypos,'k--', label="+1 margin")
        plt.plot(xs, yneg,'k--', label="-1 margin")


    svx, svy = sv
    plt.scatter(svx, svy, s=140, facecolors='none', edgecolors='k',
                linewidths=1.5, label="Support Vectors")

    plt.title(f"{title}\nmargin = {margin:.4f}")
    plt.xlabel("X1"); plt.ylabel("X2")
    plt.grid(True); plt.legend(loc="best")
    plt.show()

xr = [1, 2, 3, 4, 5, 6, 7, 4, 9, 1]
yr = [6, 7, 8, 9, 10, 9, 8, 9, 1, 11]

xb = [1, 2, 3, 2, 5, 3, 7, 8, 9, 1]
yb = [-1, 0, 1, 2, 3, 2, 1, 0, -1, -2]

w, margin, sv, sv_idx, clf = fit_linear_svm(xr, yr, xb, yb, C=1e3)
# print("w = [b, w1, w2] =", w)
# print("margin =", margin)
# print("support vector indices (trong X) =", sv_idx)
# print("n_support_ (mỗi lớp) =", clf.n_support_)
# print("dual_coef_ (alpha*y) shape =", clf.dual_coef_.shape)

X = np.vstack([np.column_stack([xr, yr]), np.column_stack([xb, yb])])
y = np.hstack([np.ones(len(xr)), -np.ones(len(xb))])
pred = clf.predict(X)
# print("accuracy =", accuracy_score(y, pred))

draw_svm(xr, yr, xb, yb, w, margin, sv)
