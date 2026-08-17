import numpy as np
import matplotlib.pyplot as plt

# # Generates u0(x)=1/(1+e^x) on x_pts grid.
def generate_u_0(x_pts):

    u_0 = 1 / (1 + np.exp(x_pts))               
    return u_0

# Generates the numerical solution grid ui,j from the initial condition u_0
# using the explicit finite-difference recurrence.
def generate_u_ij(u_0,t_pts, x_pts, eps, h):

    u = np.zeros((len(t_pts), len(x_pts)))
    u[0] = u_0

    i = 0
    while i+1 < len(t_pts):

        u[i+1, 1:-1] = u[i, 1:-1] + eps * (
        (u[i, 2:] + u[i, :-2] - 2*u[i, 1:-1]) / h**2
        + u[i, 1:-1] * (1 - u[i, 1:-1])
        )   
        u[i+1, 0] = 1   # to the left its invaded
        u[i+1, -1] = 0  # to the right its yet to be invaded
        i += 1

    return u

# Generates the numerical U and V profiles using recurrence relations
# for the traveling-wave system at wave speed c.
def generate_U_V(U_0, V_0, x_pts, h, c):

    U = np.zeros(len(x_pts))
    V = np.zeros(len(x_pts))
    U[0], V[0] = U_0, V_0

    i = 0
    while i < (len(x_pts) - 1) :
        U[i+1] = U[i] + h * V[i]
        V[i+1] = V[i] + h * (-c * V[i] - U[i] * (1 - U[i]))
        i += 1

    return U, V

def main():

    # Sets up the paramteres for u,i,j
    x_pts = np.linspace(-15,25, 801)
    t_pts = np.linspace(0, 10, 10001)
    h = x_pts[1] - x_pts[0]
    eps = t_pts[1] - t_pts[0]

    # Generate u_i,j grid
    u_0 = generate_u_0(x_pts)
    u = generate_u_ij(u_0, t_pts, x_pts, eps, h)

    # Plots the numerical solution at selected times to visualize
    # the propagation of the wave front and non-negativity of solutions.
    time_values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    
    for t in time_values:
        idx = int(t / eps)
        plt.plot(x_pts, u[idx], label=f"t={t}")

    plt.xlim(-10, 10)
    plt.xlabel("x")
    plt.ylabel("u(t,x)")
    plt.title("u(t,x)")
    plt.legend()
    plt.grid()
    plt.show()

    # Sets up parameters for U_i and V_i
    U_0 = 0.99            # as close as possible to 0
    V_0 = -0.01          # to make U move towards 0 as intended
    x_pts = np.linspace(-20, 20, 801)

    c = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]       # list of different c values
    U = np.zeros((len(c), len(x_pts)))
    V = np.zeros((len(c), len(x_pts)))

    # Generates all of our differnet U, V values
    i = 0
    while i < len(c):
        U[i], V[i] = generate_U_V(U_0, V_0, x_pts, h, c[i])
        i += 1

    # Plots U vs xi
    for i in range(len(c)):
        plt.plot(x_pts, U[i], label=f"c={c[i]}")

    plt.xlabel("ξ")
    plt.ylabel("U(ξ)")
    plt.title("U(ξ)")
    plt.legend()
    plt.grid()
    plt.show() 

    # Plots V vs U aka the (U,V) plane
    for i in range(len(c)):
        plt.plot(U[i], V[i], label=f"c={c[i]}")

    plt.xlabel("U(ξ)")
    plt.ylabel("V(ξ)")
    plt.title("(U,V) Plane")
    plt.legend()
    plt.grid()
    plt.show()    

if __name__ == "__main__":
    main()