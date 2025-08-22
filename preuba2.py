import math
import numpy as np
import time
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import matplotlib.pyplot as plt

# Configuración de conexión
client = RemoteAPIClient()
sim = client.require('sim')
print('Conectado a CoppeliaSim')

# Cargar escena
sim.loadScene('C:/Users/rompo/Desktop/CUCEI/Proyectos/Simulation/Pionner.ttt')

# Obtener handles de objetos
left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')
robot = sim.getObject('/PioneerP3DX')

# Parámetros del robot Pioneer P3DX
R = 0.0975  # Radio de rueda [m]
L = 0.1905  # Distancia entre ruedas [m]
D = 0.0     # Distancia del punto de control al centro (0 = centro del eje)

# Parámetros de simulación
dt = 0.05
T_total = 45  # Tiempo total de simulación [s]

# Ganancias del controlador (aumentadas para mejor seguimiento)
K = np.diag([1.5, 1.0])

# Parámetros de la trayectoria hipotrocoide
c = 0.7    # Factor de escala
a = 0.50   # Radio del círculo grande
b = 0.75   # Radio del círculo pequeño
omega = 2*np.pi/T_total  # Frecuencia para completar la trayectoria

# Obtener pose inicial
pose = sim.getObjectPose(robot, -1)
print(f'Pose inicial del robot: {pose}')

# Iniciar simulación en modo paso a paso
sim.setStepping(True)
sim.startSimulation()

# Listas para almacenar datos
ph_list = []
ph_d_list = []
q_list = []
t_list = []
error_list = []

print("Iniciando control de trayectoria...")

for step in range(int(T_total / dt)):
    t = step * dt
    
    # Trayectoria deseada (hipotrocoide)
    tau = omega * t  # Parámetro temporal normalizado
    
    xh_d = c * ((a - b) * np.cos(tau) + b * np.cos((a/b) -1))
    yh_d = c * ((a - b) * np.sin(tau) - b * np.sin((a/b) -1))
    
    # Derivadas de la trayectoria
    xh_dp = c * omega * (-(a - b) * np.sin(tau) - (a - b) * np.sin((a/b) -1))
    yh_dp = c * omega * ((a - b) * np.cos(tau) - (a - b) * np.cos((a/b) -1))
    
    # Estados deseados
    ph_d = np.array([xh_d, yh_d])
    ph_dp = np.array([xh_dp, yh_dp])
    
    # Obtener estado actual del robot
    p = sim.getObjectPosition(robot, -1)
    yaw = sim.getObjectOrientation(robot, -1)[2]
    
    # Punto de control (centro del robot si D=0)
    ph = np.array(p[0:2]).reshape((2,1)) + D * np.array([[math.cos(yaw)], [math.sin(yaw)]])
    
    # Error de seguimiento
    e = ph_d.reshape((2,1)) - ph
    error_magnitude = np.linalg.norm(e)
    
    # Ley de control
    q = np.array([[math.cos(yaw), math.sin(yaw)],
                  [-math.sin(yaw)/max(D, 0.01), math.cos(yaw)/max(D, 0.01)]]) @ \
        (ph_dp.reshape((2,1)) + K @ e)
    
    v = float(q[0])  # Velocidad lineal
    w = float(q[1])  # Velocidad angular
    
    # Conversión a velocidades de ruedas
    wr = (2*v + w*L) / (2*R)  # Rueda derecha
    wl = (2*v - w*L) / (2*R)  # Rueda izquierda
    
    # Limitación de velocidades (300°/s = 5.236 rad/s)
    max_vel = math.radians(300)
    wr = np.clip(wr, -max_vel, max_vel)
    wl = np.clip(wl, -max_vel, max_vel)
    
    # Enviar comandos a los motores
    sim.setJointTargetVelocity(left_motor, wl)
    sim.setJointTargetVelocity(right_motor, wr)
    
    # Avanzar simulación
    sim.step()
    
    # Almacenar datos para análisis
    ph_list.append(ph.flatten())
    ph_d_list.append(ph_d.flatten())
    q_list.append([v, w])
    error_list.append(error_magnitude)
    t_list.append(t)
    
    # Mostrar progreso cada 5 segundos
    if step % int(5/dt) == 0:
        print(f"Tiempo: {t:.1f}s, Error: {error_magnitude:.3f}m")

# Detener simulación
sim.stopSimulation()
print("Simulación terminada.")

# Convertir a arrays numpy para análisis
ph_arr = np.array(ph_list)
ph_d_arr = np.array(ph_d_list)
q_arr = np.array(q_list)
t_arr = np.array(t_list)
error_arr = np.array(error_list)

# --- Análisis de resultados ---
print(f"\nAnálisis de desempeño:")
print(f"Error promedio: {np.mean(error_arr):.3f} m")
print(f"Error máximo: {np.max(error_arr):.3f} m")
print(f"Error final: {error_arr[-1]:.3f} m")

# --- Gráficas ---
plt.figure(figsize=(15, 10))

# Trayectoria
plt.subplot(2, 3, 1)
plt.plot(ph_d_arr[:,0], ph_d_arr[:,1], 'r--', linewidth=2, label='Trayectoria deseada')
plt.plot(ph_arr[:,0], ph_arr[:,1], 'b-', linewidth=1, label='Trayectoria real')
plt.plot(ph_d_arr[0,0], ph_d_arr[0,1], 'go', markersize=8, label='Inicio')
plt.plot(ph_d_arr[-1,0], ph_d_arr[-1,1], 'ro', markersize=8, label='Final')
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.title('Trayectoria del robot')
plt.grid(True)
plt.axis('equal')
plt.legend()

# Velocidades
plt.subplot(2, 3, 2)
plt.plot(t_arr, q_arr[:,0], 'b-', label='Velocidad lineal v [m/s]')
plt.plot(t_arr, q_arr[:,1], 'r-', label='Velocidad angular w [rad/s]')
plt.xlabel('Tiempo [s]')
plt.ylabel('Velocidades')
plt.title('Velocidades de control')
plt.grid(True)
plt.legend()

# Error de seguimiento
plt.subplot(2, 3, 3)
plt.plot(t_arr, error_arr, 'g-', linewidth=2)
plt.xlabel('Tiempo [s]')
plt.ylabel('Error [m]')
plt.title('Error de seguimiento')
plt.grid(True)

# Error en X
plt.subplot(2, 3, 4)
error_x = ph_d_arr[:,0] - ph_arr[:,0]
plt.plot(t_arr, error_x, 'b-')
plt.xlabel('Tiempo [s]')
plt.ylabel('Error X [m]')
plt.title('Error en coordenada X')
plt.grid(True)

# Error en Y
plt.subplot(2, 3, 5)
error_y = ph_d_arr[:,1] - ph_arr[:,1]
plt.plot(t_arr, error_y, 'r-')
plt.xlabel('Tiempo [s]')
plt.ylabel('Error Y [m]')
plt.title('Error en coordenada Y')
plt.grid(True)

# Velocidades de ruedas
plt.subplot(2, 3, 6)
wr_arr = (2*q_arr[:,0] + q_arr[:,1]*L) / (2*R)
wl_arr = (2*q_arr[:,0] - q_arr[:,1]*L) / (2*R)
plt.plot(t_arr, np.degrees(wr_arr), 'b-', label='Rueda derecha [°/s]')
plt.plot(t_arr, np.degrees(wl_arr), 'r-', label='Rueda izquierda [°/s]')
plt.xlabel('Tiempo [s]')
plt.ylabel('Velocidad angular [°/s]')
plt.title('Velocidades de ruedas')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

print("Análisis completado.")