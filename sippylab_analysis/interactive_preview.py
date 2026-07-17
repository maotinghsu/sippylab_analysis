# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""Interactive PyQtGraph QC viewers + intrinsic preview.

behavior_ephys_preview        -> Intermediate v2 version (has sweep_type)
behavior_ephys_preview_3panel -> Individual_analysis version (pulse_frame only)
"""
import numpy as np
from PyQt5.QtWidgets import QApplication, QMessageBox
try:
    import pyqtgraph as pg
except Exception:
    pg = None


def Behavior_ephys_preview(data, sample_rate, pulse_frame, sweep_type, *,
                           cell_id=None, lfp_region_default=None,
                           lfp_region_cached=None):
    """
    Plots electrophysiology data using PyQtGraph in a 3-panel stacked subplot.
    Returns 'YES' or 'NO' and onset/offset times based on user input.
    """
    sound_pulse_sec = 0.1
    
    # 1. Safely extract the NEW column headers
    pulse = list(pulse_frame['Wavesurfer'])
    
    try:
        tone = list(pulse_frame['state_id'])
    except KeyError:
        print("CRITICAL ERROR: 'state_id' not found in behavioral data. Check align_gostate_behavior output.")
        return 'NO', None, None
    
    # 2. Initialize the layout
    win = pg.GraphicsLayoutWidget(show=True, title="Behavior Ephys Preview")
    win.resize(1000, 800) 
    plots = [] 
    
    # 3. Loop through the data dictionary to create subplots
    for i, (name, ephys) in enumerate(data.items()):
        
        if name == 'Vm':
            unit, color = 'mV', 'w' 
        elif name == 'LFP':
            unit, color = 'uV', 'c' 
        elif name == 'Licks':
            unit, color = 'V', 'y' 
        else:
            unit, color = 'a.u.', 'g' 
        
        time_x = np.arange(len(ephys)) / sample_rate
        p = win.addPlot(title=name)
        
        # Add Legend (Only on the first top plot)
        if i == 0:
            p.addLegend(offset=(10, 10))
            if sweep_type == 'GoNoGo':
                p.plot([], [], pen=pg.mkPen((255, 0, 0), width=5), name='Go Trial')
                p.plot([], [], pen=pg.mkPen((0, 255, 0), width=5), name='NoGo Trial')
                p.plot([], [], pen=pg.mkPen((128, 0, 128), width=5), name='Catch Trial')
            else:
                p.plot([], [], pen=pg.mkPen((150, 150, 150), width=5), name='Tone')

        # Link X-axis to the very first plot 
        if i > 0:
            p.setXLink(plots[0])
        plots.append(p)
        
        p.plot(time_x, ephys, pen=color)
        p.setLabel('left', name, units=unit)
        
        if i == len(data) - 1: 
            p.setLabel('bottom', "Time", units='s')
        
        p.showGrid(x=True, y=True)
        
        # 4. Map the new state strings to the overlay brushes
        for index, pulses in enumerate(pulse):
            if np.isnan(pulses):
                continue
                
            start_sec = pulses / sample_rate
            end_sec = start_sec + sound_pulse_sec
            tone_id = tone[index]
            
            # UPDATED: Mapping the new string outputs
            if tone_id == 'Go':
                bar_color = (255, 0, 0, 90)     # Red
            elif tone_id == 'NoGo':
                bar_color = (0, 255, 0, 90)     # Green
            elif tone_id in ('CatchTrial', 'CatchGo', 'CatchNoGo'):  # all catch -> one purple bar
                bar_color = (128, 0, 128, 90)   # Purple
            elif tone_id == 'Tone':
                bar_color = (150, 150, 150, 90) # Grey
            else:
                bar_color = (150, 150, 150, 90) # Fallback Gray
                
            lr = pg.LinearRegionItem(
                values=[start_sec, end_sec], 
                brush=pg.mkBrush(bar_color), 
                pen=pg.mkPen(None),       
                hoverPen=pg.mkPen(None),   
                movable=False
            )
            p.addItem(lr)
        
        win.nextRow()

    # 5. Execute the Qt event loop
    pg.exec()
    
    # 6. Get user input
    while True:
        user_ans = input("Include this cell in the dataset? (YES/NO): ").strip().upper()
        if user_ans in ['YES', 'NO']:
            if user_ans == 'YES':
                try:
                    start_ans = float(input("Enter the onset time in seconds: ").strip())
                    end_ans = float(input("Enter the offset time in seconds: ").strip())
                    
                    if end_ans > time_x[-1]:
                        end_ans = time_x[-1] 
                        
                    return user_ans, start_ans, end_ans
                    
                except ValueError:
                    print("Invalid time entered. Please enter numbers only.")
                    continue
            else:
                return user_ans, None, None
        else:
            print("Invalid input. Please type YES or NO.") 


def Behavior_ephys_preview_3panel(data, sample_rate, pulse_frame):
    """
    Plots electrophysiology data using PyQtGraph in a 3-panel stacked subplot.
    Returns 'YES' or 'NO' and onset/offset times based on user input after closing the plot.
    """
    # Duration of the sound pulse in SECONDS
    sound_pulse_sec = 0.1
    
    # Convert to lists to ensure clean indexing (avoids Pandas index mismatch issues)
    pulse = list(pulse_frame['Wavesurfer'])
    tone = list(pulse_frame['state_id'])
    
    # 1. Initialize the layout
    win = pg.GraphicsLayoutWidget(show=True, title="Behavior Ephys Preview")
    win.resize(1000, 800) 

    plots = [] 
    
    # 2. Loop through the data dictionary to create subplots
    for i, (name, ephys) in enumerate(data.items()):
        
        if name == 'Vm':
            unit = 'mV'
            color = 'w' 
        elif name == 'LFP':
            unit = 'uV'
            color = 'c' 
        elif name == 'Licks':
            unit = 'V'
            color = 'y' 
        else:
            unit = 'a.u.'
            color = 'g' 
        
        # Create the X-axis time array in SECONDS
        time_x = np.arange(len(ephys)) / sample_rate
        
        p = win.addPlot(title=name)
        # --- NEW: ADD LEGEND (Only on the first top plot) ---
        if i == 0:
            # Create the legend and position it in the top right corner
            legend = p.addLegend(offset=(10, 10))
            
            # Draw "invisible" empty lines using the fully opaque versions of your colors
            # Passing empty arrays [] means nothing is actually drawn on the graph!
            p.plot([], [], pen=pg.mkPen((255, 0, 0), width=5), name='Go Trial')
            p.plot([], [], pen=pg.mkPen((0, 255, 0), width=5), name='NoGo Trial')
            p.plot([], [], pen=pg.mkPen((128, 0, 128), width=5), name='Catch Trial')
        # ----------------------------------------------------
        # Link X-axis to the very first plot 
        if i > 0:
            p.setXLink(plots[0])
        plots.append(p)
        
        p.plot(time_x, ephys, pen=color)
        p.setLabel('left', name, units=unit)
        
        if i == len(data) - 1: 
            p.setLabel('bottom', "Time", units='s')
        
        p.showGrid(x=True, y=True)
        
        # FIXED: Iterate over 'pulse', not the whole dataframe
        for index, pulses in enumerate(pulse):
            
            # Skip NaNs just in case there's a missing wave surfer timestamp
            if np.isnan(pulses):
                continue
                
            start_sec = pulses / sample_rate
            end_sec = start_sec + sound_pulse_sec
            tone_id = tone[index]
            
            if tone_id == 'Go':
                bar_color = (255, 0, 0, 90)     # Red
            elif tone_id == 'NoGo':
                bar_color = (0, 255, 0, 90)     # Green
            elif tone_id in ('CatchTrial', 'CatchGo', 'CatchNoGo'):  # all catch -> one purple bar
                bar_color = (128, 0, 128, 90)   # Purple
            else:
                bar_color = (150, 150, 150, 90) # FIXED: Fallback Gray for safety
                
            #lr = pg.LinearRegionItem(values=[start_sec, end_sec], 
            #                         brush=pg.mkBrush(bar_color), 
            #                         movable=False)
            lr = pg.LinearRegionItem(
                values=[start_sec, end_sec], 
                brush=pg.mkBrush(bar_color), 
                pen=pg.mkPen(None),        # <--- Removes the default solid edge lines
                hoverPen=pg.mkPen(None),   # <--- Stops the edge from turning yellow if your mouse touches it
                movable=False
            )
            p.addItem(lr)
            p.addItem(lr) 
        
        win.nextRow()

    # 3. Execute the Qt event loop
    pg.exec()
    
    # 4. Get user input
    while True:
        user_ans = input("Include this cell in the dataset? (YES/NO): ").strip().upper()
        if user_ans in ['YES', 'NO']:
            if user_ans == 'YES':
                try:
                    start_ans = float(input("Enter the onset time in seconds: ").strip())
                    end_ans = float(input("Enter the offset time in seconds: ").strip())
                    
                    # FIXED: Changed == to =
                    if end_ans > time_x[-1]:
                        end_ans = time_x[-1] 
                        
                    return user_ans, start_ans, end_ans
                    
                except ValueError:
                    print("Invalid time entered. Please enter numbers only.")
                    continue
            else:
                return user_ans, None, None
        else:
            print("Invalid input. Please type YES or NO.")      


def intrinsic_plotting_preview(data, sample_rate, *, cell_id=None,
                               brain_region_default=None):
    """
    Plots electrophysiology data using PyQtGraph.
    Returns 'YES' or 'NO' based on user input after closing the plot.
    """
    # 1. Generate the X-axis (Time) based on your sample rate
    time_x = np.arange(len(data)) / sample_rate
    
    # 2. Create the plot window
    # pg.plot() automatically creates a window and plots the data
    plot_window = pg.plot(time_x, data, title="Intrinsic Data Preview")
    
    # 3. Customize the plot (optional but helpful)
    plot_window.setLabel('left', 'Vm (mV)') # Update units as needed
    plot_window.setLabel('bottom', 'Time', units='s')
    plot_window.showGrid(x=True, y=True)
    
    # 4. Execute the Qt event loop
    # This keeps the window open and blocks the rest of your script from 
    # running until you close the graph window.
    pg.exec()
    
    # 5. Get user input after the window is closed
    while True:
        user_ans = input("Include this cell in the dataset? (YES/NO): ").strip().upper()
        if user_ans in ['YES', 'NO']:
            if user_ans == 'YES':
                cell_ans = input("Enter neuron type (Type 'MSN' to allow Optopatch, or 'CIN', 'FSI', etc.): ").strip().upper()
                height_value = float(input("Enter height for this cell: ").strip())
                return user_ans,cell_ans, height_value
            else:
                return user_ans,None, None
        print("Invalid input. Please type YES or NO.")


def intrinsic_qc_preview(cell_name, rheo, wid_ave, resting_vm, amplitude):
    """
    Creates a quick PyQt popup box to QC specific intrinsic properties.
    """
    # Safely format the numbers (in case any of them are None)
    r_str = f"{rheo:.2f}" if rheo is not None else "None"
    w_str = f"{wid_ave:.2f}" if wid_ave is not None else "None"
    rmp_str = f"{resting_vm:.2f}" if resting_vm is not None else "None"
    amp_str = f"{amplitude:.2f}" if amplitude is not None else "None"

    # Set up the popup window
    if QApplication.instance() is None:
        QApplication([])
    msg = QMessageBox()
    msg.setIcon(QMessageBox.Information)
    msg.setWindowTitle(f"Intrinsic QC: Cell {cell_name}")
    msg.setText(f"<b>Review extracted properties for Cell {cell_name}:</b>")
    
    details = (
        f"• Rheobase:  {r_str} pA\n"
        f"• AP 1/2 Width:  {w_str} ms\n"
        f"• Resting Vm:  {rmp_str} mV\n"
        f"• Amplitude:  {amp_str} mV"
    )
    msg.setInformativeText(details)
    
    # Add Yes/No buttons
    msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
    msg.setDefaultButton(QMessageBox.Yes)

    # Executing the box pauses the script until you click a button
    response = msg.exec_()

    if response == QMessageBox.Yes:
        return 'YES'
    else:
        return 'NO'
