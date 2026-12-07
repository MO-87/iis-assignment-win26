import numpy as np

L1, L2, Lg = 0.45, 0.40, 0.12

## E5 :: Forward Kinematics
def forward_kinematics(x_base, q):
    angles = np.cumsum(q)
    lengths = np.array([L1, L2, Lg])
    x_tcp = x_base + 0.15 + np.sum(lengths * np.cos(angles))
    y_tcp = 0.45 + np.sum(lengths * np.sin(angles))
    return np.array([x_tcp, y_tcp, angles[-1]])


def inverse_kinematics(x_base, target):
    x, y, phi = target
    x_r = x - Lg * np.cos(phi) - (x_base + 0.15)
    y_r = y - Lg * np.sin(phi) - 0.45
    d = np.hypot(x_r, y_r)
    if not abs(L1 - L2) - 1e-12 <= d <= L1 + L2 + 1e-12:
        return None

    c2 = (d**2 - L1**2 - L2**2) / (2 * L1 * L2)
    q2 = -np.arccos(np.clip(c2, -1, 1))
    q1 = np.arctan2(y_r, x_r) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    q3 = phi - q1 - q2
    return np.array([q1, q2, q3])

## E6 :: Horizontal Grasp
target = np.array([1.48, 0.82, 0.0])
d_initial = np.hypot(target[0] - Lg - 0.45, target[1] - 0.45)
q_grasp = inverse_kinematics(0.55, target)
print('E6:')
print(f'Initial shoulder-to-wrist distance: {d_initial:.6f} m')
print('Reachable initially:', inverse_kinematics(0.30, target) is not None)
print('Joint angles (degrees):', np.round(np.degrees(q_grasp), 6))
print('FK check:', np.round(forward_kinematics(0.55, q_grasp), 6))
assert np.allclose(forward_kinematics(0.55, q_grasp), target)


## E7 :: Jacobian and joint velocities
def jacobian(q):
    a1, a2, a3 = np.cumsum(q)
    return np.array([
        [-L1*np.sin(a1)-L2*np.sin(a2)-Lg*np.sin(a3), -L2*np.sin(a2)-Lg*np.sin(a3), -Lg*np.sin(a3)],
        [ L1*np.cos(a1)+L2*np.cos(a2)+Lg*np.cos(a3),  L2*np.cos(a2)+Lg*np.cos(a3),  Lg*np.cos(a3)],
        [1.0, 1.0, 1.0]
    ])

J = jacobian(q_grasp)
v = np.array([0.15, 0, 0])
q_dot = np.linalg.solve(J, v)
print('\nE7:')
print('Jacobian:\n', np.round(J, 6))
print('Joint velocities (rad/s):', np.round(q_dot, 6))
print('Cartesian velocity check:', np.round(J @ q_dot, 6))
assert np.allclose(J @ q_dot, v)

## E8 :: Singularity and base movement
target_deep = np.array([1.67, 0.45, 0.0])
x_base_initial = 0.30
x_base_boundary = target_deep[0] - 0.15 - (L1 + L2 + Lg)
J_straight = jacobian(np.zeros(3))
q2_desired = np.radians(-45)
d_w = np.sqrt(L1**2 + L2**2 + 2*L1*L2*np.cos(q2_desired))
x_base_new = target_deep[0] - 0.15 - Lg - d_w
delta_x = x_base_new - x_base_initial
wheel_angle = delta_x / 0.10
q_bent = inverse_kinematics(x_base_new, target_deep)
print('\nE8:')
print('Reachable at the stated base position:', inverse_kinematics(x_base_initial, target_deep) is not None)
print(f'Base position at the singularity: {x_base_boundary:.6f} m')
print('Jacobian at the boundary:\n', J_straight)
print('Determinant:', np.linalg.det(J_straight))
print(f'New base position: {x_base_new:.6f} m')
print(f'Total base movement: {delta_x:.6f} m')
print(f'Wheel rotation: {wheel_angle:.6f} rad / {np.degrees(wheel_angle):.6f} degrees')
print('Bent joint angles (degrees):', np.round(np.degrees(q_bent), 6))
print('FK check:', np.round(forward_kinematics(x_base_new, q_bent), 6))
assert np.isclose(q_bent[1], q2_desired)
assert np.allclose(forward_kinematics(x_base_new, q_bent), target_deep)

## E9 :: Base traction and wheel torque
m_base, m1, m2, mg = 25.0, 3.0, 2.0, 0.5
g = 9.81
r_w = 0.10
m_total = m_base + m1 + m2 + mg
F_wheel = m_total * 0.8
tau_w = F_wheel * r_w
print('E9:')
print(f'Traction force: {F_wheel:.4f} N')
print(f'Total wheel torque: {tau_w:.4f} N m')

## E10 :: Static gravity torques
tau_g1 = g * (m1*L1 + m2*(L1+L2) + mg*(L1+L2+Lg))
tau_g2 = g * (m2*L2 + mg*(L2+Lg))
tau_g3 = g * mg * Lg
tau_g = np.array([tau_g1, tau_g2, tau_g3])
print('\nE10:')
print('Gravity holding torques (N m):', np.round(tau_g, 6))

## E11 :: Elbow acceleration
I22 = m2 * L2**2 + mg * (L2 + Lg)**2
tau2 = I22 * 1.5 + tau_g2
print('\nE11:')
print(f'Elbow inertia: {I22:.4f} kg m^2')
print(f'Additional acceleration torque: {I22 * 1.5:.4f} N m')
print(f'Total elbow torque: {tau2:.4f} N m')

## E12 :: Dry carton slip edge
m = 1.06
mu_dry, mu_wet = 0.35, 0.18
a_y = 2.0
k_obj = 800.0
d_max = 0.030
w_m = 0.08


def min_grasp_force(mu, a):
    return m * (g + a) / (2 * mu)

Fn_min = min_grasp_force(mu_dry, a_y)
print('E12:')
print(f'Minimum normal force: {Fn_min:.6f} N per finger')

## E13 :: Grasp corridor
Fn_max = k_obj * d_max
d_min = Fn_min / k_obj
w_min = w_m - 2*d_max
w_max = w_m - 2*d_min
print('\nE13:')
print(f'Force corridor: [{Fn_min:.6f}, {Fn_max:.6f}] N per finger')
print(f'Width window: [{w_min:.6f}, {w_max:.6f}] m')

## E14 :: Wet carton
Fn_wet = min_grasp_force(mu_wet, a_y)
d_wet = Fn_wet / k_obj
print('\nE14:')
print(f'Wet carton minimum force: {Fn_wet:.6f} N per finger')
print(f'Indentation per side: {d_wet * 1000:.4f} mm')
print('Safe side-pinch lift possible:', Fn_wet <= Fn_max)
print(f'Wet carton force at zero acceleration: {min_grasp_force(mu_wet, 0):.6f} N per finger')

## E15 :: Additional holding torques from payload
f_ext = np.array([0.0, -m*g, 0.0])
delta_tau = -jacobian(q_grasp).T @ f_ext
print('\nE15:')
print('External wrench:', f_ext)
print('Additional holding torques (N m):', np.round(delta_tau, 6))
