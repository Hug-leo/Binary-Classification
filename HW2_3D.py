import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
from sklearn.svm import SVC

def fit_linear_svm_3d(X_pos, X_neg, C=1e3):

    X = np.vstack([X_pos, X_neg])
    y = np.hstack([np.ones(len(X_pos)), -np.ones(len(X_neg))])

    clf = SVC(kernel="linear", C=C)
    clf.fit(X, y)

    w1, w2, w3 = clf.coef_[0]
    b = clf.intercept_[0]
    w = [b, w1, w2, w3]
    margin = 1.0 / np.linalg.norm([w1, w2, w3])

    return w, margin, clf.support_vectors_, clf.support_, clf

def _plane_from_w(w, xs, ys, offset=0.0):

    b, w1, w2, w3 = w
    return -(w1*xs + w2*ys + (b - offset)) / w3

def draw_svm_3d(X_pos, X_neg, w, margin, sv, title="Linear SVM — 3D"):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(X_pos[:,0], X_pos[:,1], X_pos[:,2], c='r', marker='o', label='Positive (+1)', alpha=0.9)
    ax.scatter(X_neg[:,0], X_neg[:,1], X_neg[:,2], c='b', marker='s', label='Negative (-1)', alpha=0.9)


    ax.scatter(sv[:,0], sv[:,1], sv[:,2], s=140, facecolors='none', edgecolors='k', linewidths=1.5, label='Support Vectors')

    allX = np.vstack([X_pos, X_neg])
    x_min, x_max = allX[:,0].min()-1, allX[:,0].max()+1
    y_min, y_max = allX[:,1].min()-1, allX[:,1].max()+1
    xs, ys = np.meshgrid(np.linspace(x_min, x_max, 20),
                         np.linspace(y_min, y_max, 20))

    b, w1, w2, w3 = w
    eps = 1e-12

    if abs(w3) > eps:
        z0   = _plane_from_w(w, xs, ys, offset=0.0)  
        zpos = _plane_from_w(w, xs, ys, offset=+1.0) 
        zneg = _plane_from_w(w, xs, ys, offset=-1.0) 
        ax.plot_surface(xs, ys, z0,   alpha=0.25, edgecolor='none', color='g')
        ax.plot_surface(xs, ys, zpos, alpha=0.15, edgecolor='none', color='k')
        ax.plot_surface(xs, ys, zneg, alpha=0.15, edgecolor='none', color='k')
    else:

        z_min, z_max = allX[:,2].min()-1, allX[:,2].max()+1
        xs_line = np.linspace(x_min, x_max, 50)
        if abs(w2) > eps:
            ys_line = -(w1*xs_line + b)/w2
            z1 = np.full_like(xs_line, z_min)
            z2 = np.full_like(xs_line, z_max)
            ax.plot(xs_line, ys_line, z1, color='g')
            ax.plot(xs_line, ys_line, z2, color='g')
        else:

            x_plane = -b / w1
            ys_line = np.linspace(y_min, y_max, 50)
            z1 = np.full_like(ys_line, z_min)
            z2 = np.full_like(ys_line, z_max)
            ax.plot(np.full_like(ys_line, x_plane), ys_line, z1, color='g')
            ax.plot(np.full_like(ys_line, x_plane), ys_line, z2, color='g')

    ax.set_title(f"{title}\nmargin = {margin:.4f}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.show()


np.random.seed(0)


mean_pos = np.array([2.0, 2.0, 3.0])
mean_neg = np.array([-1.0, -1.5, 0.0])
cov = np.diag([0.6, 0.6, 0.6])

X_pos = np.random.multivariate_normal(mean_pos, cov, size=60)
X_neg = np.random.multivariate_normal(mean_neg, cov, size=60)

w, margin, sv, sv_idx, clf = fit_linear_svm_3d(X_pos, X_neg, C=1e3)
# print("w = [b, w1, w2, w3] =", w)
# print("margin =", margin)
# print("n_support_ (mỗi lớp) =", clf.n_support_)
# print("SV indices (trong X ghép) =", sv_idx)

draw_svm_3d(X_pos, X_neg, w, margin, sv)
