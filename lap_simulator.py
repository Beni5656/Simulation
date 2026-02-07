import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# Class that Simulates the Lap Time 
class LapSimulator:
    # Create an object which has all the parameters of the car
    def __init__(self, CONSTANTS):
        self.mass = CONSTANTS['mass']
        self.tire_radius = CONSTANTS['tire_radius']
        self.drive_ratio = CONSTANTS['drive_ratio']
        self.mu = CONSTANTS['mu']
        self.g = 9.81
        
        self.Cd = CONSTANTS['Cd']
        self.frontal_area = CONSTANTS['frontal_area']
        self.drivetrain_eff = CONSTANTS['drivetrain_eff']
        self.rho = 1.225
    
    # Get RPM and Torque Values
    def load_motor_data(self):
        motor_data = pd.read_csv('motor_curve.csv')
        self.motor_rpm = motor_data['RPM'].values.astype(float)
        self.motor_torque = motor_data['Torque'].values.astype(float)
        self.torque_interp = interp1d(self.motor_rpm, self.motor_torque, fill_value='extrapolate')
    
    # Get the distance and radius values
    def load_track_data(self):
        track_data = pd.read_csv('track.csv')
        self.track_distance = track_data['Distance'].values.astype(float)
        self.track_radius = track_data['Radius'].values.astype(float)

    # Use the Formula v = sqrt(mu * g * r) to get the velocity at the corner speed
    def get_max_velocity(self, radius):
        if radius == 0:
            v_max = np.inf
        else:
            v_max = np.sqrt(self.mu * self.g * radius)
        return v_max
    
    # Get the motor torque based on the motor rpm using the data given
    def get_motor_force(self, velocity):
        wheel_speed_rpm = (velocity / (2 * np.pi * self.tire_radius)) * 60
        motor_rpm = wheel_speed_rpm * self.drive_ratio
        
        if motor_rpm < self.motor_rpm[0]:
            torque = self.motor_torque[0]
        elif motor_rpm > self.motor_rpm[-1]:
            torque = self.motor_torque[-1]
        else:
            torque = self.torque_interp(motor_rpm)
        
        F_motor = (torque * self.drive_ratio * self.drivetrain_eff) / self.tire_radius
        
        return F_motor
    
    # Calculate the drag force
    def get_drag_force(self, velocity):
        return 0.5 * self.rho * self.Cd * self.frontal_area * velocity**2
    
    # Get the max acceleration of the car based on the motor force and the traction force
    def get_max_accel(self, velocity, radius):
        F_motor = self.get_motor_force(velocity)
        F_drag = self.get_drag_force(velocity)
        F_applied = F_motor - F_drag
        
        F_traction_max = self.mu * self.g * self.mass
        
        if radius > 0:
            a_lat = velocity**2 / radius
            a_lat_frac = a_lat / (self.mu * self.g)
            if a_lat_frac >= 1.0:
                return 0.0
            a_long_max_fraction = np.sqrt(1 - a_lat_frac**2)
            F_traction_available = F_traction_max * a_long_max_fraction
        else:
            F_traction_available = F_traction_max
        
        F_actual = min(F_applied, F_traction_available)
        a_max = F_actual / self.mass
        
        return a_max
    
    # Get the max deceleration of the car based on the available braking force
    def get_max_decel(self, velocity, radius):
        F_brake_max = self.mu * self.g * self.mass
        
        if radius > 0:
            a_lat = velocity**2 / radius
            a_lat_frac = a_lat / (self.mu * self.g)
            if a_lat_frac >= 1.0:
                return 0.0
            a_long_max_fraction = np.sqrt(1 - a_lat_frac**2)
            F_brake_available = F_brake_max * a_long_max_fraction
        else:
            F_brake_available = F_brake_max
        
        a_min = -F_brake_available / self.mass
        
        return a_min
    
    def simulate_lap(self):
        n_points = len(self.track_distance)
        
        v_forward = np.zeros(n_points)
        v_backward = np.zeros(n_points)
        v_final = np.zeros(n_points)
        
        # Create the forward Pass
        v_forward[0] = 0.0
        
        for i in range(1, n_points):
            ds = self.track_distance[i] - self.track_distance[i-1]
            v_prev = v_forward[i-1]
            radius = self.track_radius[i]
            
            v_corner_max = self.get_max_velocity(radius)
            a_max = self.get_max_accel(v_prev, radius)
            v_squared = v_prev**2 + 2 * a_max * ds
            
            if v_squared < 0:
                v_squared = 0
                
            v_forward[i] = min(np.sqrt(v_squared), v_corner_max)
        
        # Create the backward Pass
        v_backward[-1] = v_forward[-1]
        
        for i in range(n_points - 2, -1, -1):
            ds = self.track_distance[i+1] - self.track_distance[i]
            v_next = v_backward[i+1]
            radius = self.track_radius[i]
            
            v_corner_max = self.get_max_velocity(radius)
            a_min = self.get_max_decel(v_next, radius)
            v_squared = v_next**2 - 2 * a_min * ds
            
            if v_squared < 0:
                v_squared = 0
                
            v_backward[i] = min(np.sqrt(v_squared), v_corner_max)
        
        v_final = np.minimum(v_forward, v_backward)
        
        # Calculate total time, power, energy, lat_accel, motor_torque
        time = np.zeros(n_points)
        acceleration = np.zeros(n_points)
        lat_accel = np.zeros(n_points)
        motor_torque = np.zeros(n_points)
        power = np.zeros(n_points)
        energy = 0.0
        
        for i in range(1, n_points):
            ds = self.track_distance[i] - self.track_distance[i-1]
            v_avg = (v_final[i] + v_final[i-1]) / 2
            
            if v_avg > 0:
                dt_segment = ds / v_avg
                time[i] = time[i-1] + dt_segment
                
                dv = v_final[i] - v_final[i-1]
                acceleration[i] = dv / dt_segment if dt_segment > 0 else 0
                
                if self.track_radius[i] > 0:
                    lat_accel[i] = v_final[i]**2 / self.track_radius[i]
                
                wheel_rpm = (v_final[i] / self.tire_radius) * (60 / (2 * np.pi))
                motor_rpm = wheel_rpm * self.drive_ratio
                
                if motor_rpm < self.motor_rpm[-1]:
                    motor_torque[i] = self.torque_interp(motor_rpm)
                else:
                    motor_torque[i] = self.motor_torque[-1]
                
                motor_omega = motor_rpm * 2 * np.pi / 60
                power[i] = motor_torque[i] * motor_omega
                
                energy += power[i] * dt_segment
        
        results = {
            'distance': self.track_distance,
            'velocity': v_final,
            'time': time,
            'acceleration': acceleration,
            'lat_accel': lat_accel / self.g,
            'motor_torque': motor_torque,
            'power': power / 1000,
            'lap_time': time[-1],
            'total_energy': energy / 1000,
            'radius': self.track_radius
        }
        
        return results
    
    # Plot the results
    def plot_results(self, results):
        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        fig.suptitle(f'Lap Time: {results["lap_time"]:.3f} s | Total Energy: {results["total_energy"]:.2f} kJ', fontsize=14)
        
        axes[0, 0].plot(results['time'], results['velocity'] * 3.6, linewidth=2)
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Speed (km/h)')
        axes[0, 0].set_title('Speed vs Time')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(results['distance'], results['velocity'] * 3.6, linewidth=2)
        axes[0, 1].set_xlabel('Distance (m)')
        axes[0, 1].set_ylabel('Speed (km/h)')
        axes[0, 1].set_title('Speed vs Distance')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(results['time'], results['acceleration'], linewidth=2, label='Longitudinal')
        axes[1, 0].plot(results['time'], results['lat_accel'], linewidth=2, label='Lateral (g)')
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('Acceleration (m/s² and g)')
        axes[1, 0].set_title('Acceleration vs Time')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(results['time'], results['motor_torque'], linewidth=2)
        axes[1, 1].set_xlabel('Time (s)')
        axes[1, 1].set_ylabel('Motor Torque (Nm)')
        axes[1, 1].set_title('Motor Torque vs Time')
        axes[1, 1].grid(True, alpha=0.3)
        
        axes[2, 0].plot(results['time'], results['power'], linewidth=2)
        axes[2, 0].set_xlabel('Time (s)')
        axes[2, 0].set_ylabel('Power (kW)')
        axes[2, 0].set_title('Power Draw vs Time')
        axes[2, 0].grid(True, alpha=0.3)
        
        self.ggv_diagram(axes[2, 1])
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def ggv_diagram(self, ax):
        velocities = np.linspace(0, 60, 30)
        
        for v in velocities:
            lat_accels_pos = []
            lat_accels_neg = []
            long_accels_pos = []
            long_accels_neg = []
            
            for a_lat_g in np.linspace(0, self.mu, 50):
                a_lat = a_lat_g * self.g
                
                if a_lat <= self.mu * self.g:
                    available_long_g = np.sqrt(max(0, self.mu**2 - a_lat_g**2))
                    
                    F_motor = self.get_motor_force(v)
                    F_drag = self.get_drag_force(v)

                    a_max_motor = ((F_motor - F_drag) / self.mass) / self.g
                    
                    a_long_pos = min(a_max_motor, available_long_g)
                    a_long_neg = -available_long_g
                    
                    lat_accels_pos.append(a_lat_g)
                    lat_accels_neg.append(-a_lat_g)
                    long_accels_pos.append(a_long_pos)
                    long_accels_neg.append(a_long_neg)
            
            if lat_accels_pos:
                color_intensity = v / 60
                color = plt.cm.rainbow(color_intensity)
                ax.plot(lat_accels_pos, long_accels_pos, color=color, linewidth=2)
                ax.plot(lat_accels_neg, long_accels_pos, color=color, linewidth=2)
                ax.plot(lat_accels_pos, long_accels_neg, color=color, linewidth=2)
                ax.plot(lat_accels_neg, long_accels_neg, color=color, linewidth=2)
        
        ax.set_xlabel('Lateral Accel (g)')
        ax.set_ylabel('Longitudinal Accel (g)')
        ax.set_title('GGV Diagram')
        ax.grid(True)
        return long_accels_neg

def results_function():
    CONSTANTS = {
        'mass': 300,
        'tire_radius': 0.254,
        'drive_ratio': 4.0,
        'mu': 1.0,
        'Cd': 0.8,
        'frontal_area': 1.0,
        'drivetrain_eff': 0.90
    }
    
    sim = LapSimulator(CONSTANTS) 
    
    sim.load_motor_data()
    sim.load_track_data()
    
    results = sim.simulate_lap()
    
    fig = sim.plot_results(results)
    
print(results_function())