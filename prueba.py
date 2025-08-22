import math
import numpy as np
import time
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import matplotlib.pyplot as plt
import sympy as sp






client = RemoteAPIClient()
sim = client.require('sim')

print('Conectado a CoppeliaSim')

sim.loadScene('C:/Users/rompo/Desktop/CUCEI/Proyectos/Simulation/Pionner.ttt')
cam = sim.getObject('/PioneerP3DX/blobDetectionCamera')



left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')
robot = sim.getObject('/PioneerP3DX')


R = 0.0975 
L = 0.1905  
D = 0.1     




dt = 0.05
S = 60 
K = np.diag([0.3, 0.2]) 


pose = sim.getObjectPose(robot, -1)  # [x, y, z, qx, qy, qz, qw]
print(f'Pose inicial del robot: {pose}')
p = sim.getObjectPosition(robot, -1)
yaw = sim.getObjectOrientation(robot, -1)[2]  # solo el ángulo en z
print(yaw)

# Punto final deseado
#pf = np.array([[1.5], [-1.5]])


#A = np.hstack([np.array(p[0:2]).reshape(2,1), np.zeros((2,1)), pf, np.zeros((2,1))]) @ \
    #np.array([[1, 0, -3/(S**2), 2/(S**3)],
     #         [0, 1, -2/S, 1/(S**2)],
      #        [0, 0, 3/(S**2), -2/(S**3)],
       #       [0, 0, -1/S, 1/(S**2)]])

# Iniciar modo paso a paso
sim.setStepping(True)
sim.startSimulation()

# Guardar datos para graficar luego
ph_list = []
ph_d_list = []
q_list = []
t_list = []

c=0.7;
a= 0.30;
b=0.75;
h = 1;


r = 1.0      # radio del círculo [m]
cx = 0.0     # centro x
cy = 0.0     # centro y
omega = 2 * np.pi / S  # velocidad angular [rad/s] para dar 1 vuelta en S segundos

for step in range(int(S / dt)):
    t = step * dt



    # xh_d = cx + r * np.cos(omega * t)
    # yh_d = cy + r * np.sin(omega * t)

    # xh_dp = -r * omega * np.sin(omega * t)
    # yh_dp =  r * omega * np.cos(omega * t)
    xh_d = c*((a-b)*np.cos(t)+np.cos(t*(a/b)-1));
    yh_d = c*((a-b)*np.sin(t)-np.sin(t*(a/b)-1));

    xh_dp = h*c*(-(a-b)*np.sin(t)-(a/b)*np.sin(t*(a/b)-1))
    yh_dp = h*c*((a-b)*np.cos(t)-(a/b)*np.cos(t*(a/b)-1))

    ph_d = np.array([xh_d, yh_d])
    ph_dp = np.array([xh_dp, yh_dp])

    p = sim.getObjectPosition(robot, -1)
    yaw = sim.getObjectOrientation(robot, -1)[2]

    ph = np.array(p[0:2]).reshape((2,1)) + D * np.array([[math.cos(yaw)], [math.sin(yaw)]])

    # Control de velocidad
    e = ph_d.reshape((2,1)) - ph
    q = np.array([[math.cos(yaw), math.sin(yaw)],
                  [-math.sin(yaw)/D, math.cos(yaw)/D]]) @ (ph_dp.reshape((2,1)) + K @ e)

    v = float(q[0,0])
    w = float(q[1,0])

    # Conversión a velocidades de ruedas
    wr = (2*v + w*L)/(2*R)
    wl = (2*v - w*L)/(2*R)

    # Limitar velocidad máxima (300°/s en rad/s)
    lim = math.radians(300)
    wr = max(min(wr, lim), -lim)
    wl = max(min(wl, lim), -lim)

    # Enviar a los motores
    sim.setJointTargetVelocity(left_motor, wl)
    sim.setJointTargetVelocity(right_motor, wr)

    # Simulación paso a paso
    sim.step()

    p = sim.getObjectPosition(robot, -1)
    yaw = sim.getObjectOrientation(robot, -1)[2]


    ph_list.append(ph.flatten())
    ph_d_list.append(ph_d.flatten())
    q_list.append([v, w])
    t_list.append(t)

# Detener simulación
sim.stopSimulation()
print("Simulación terminada.")
ph_arr = np.array(ph_list)
ph_d_arr = np.array(ph_d_list)
q_arr = np.array(q_list)
t_arr = np.array(t_list)

# --- Gráfica de trayectoria ---
plt.figure()
plt.plot(ph_d_arr[:,0], ph_d_arr[:,1], 'r--', label='Trayectoria deseada')
plt.plot(ph_arr[:,0], ph_arr[:,1], 'b', label='Trayectoria real')
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.title('Trayectoria del robot')
plt.grid()
plt.axis('equal')
plt.legend()

# --- Gráfica de velocidades ---
plt.figure()
plt.plot(t_arr, q_arr[:,0], 'b', label='Velocidad lineal v')
plt.plot(t_arr, q_arr[:,1], 'r', label='Velocidad angular w')
plt.xlabel('Tiempo [s]')
plt.ylabel('Velocidades')
plt.title('Velocidades de referencia')
plt.grid()
plt.legend()

plt.show()