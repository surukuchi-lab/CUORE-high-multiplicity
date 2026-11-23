import numpy as np
import pandas as pd
import glob
import os
import matplotlib.pyplot as plt
from scipy.optimize import minimize

directory = r'C:/Users/embut/Documents/Pitt/SurukuchiResearch/CUORE-high-multiplicity/OutputFiles'

csv_files = glob.glob(os.path.join(directory, "*.csv"))

data = pd.concat([pd.read_csv(file).assign(source_file=os.path.basename(file)) 
                for file in csv_files], ignore_index=True)

timestamps = pd.to_numeric(data['time'], errors="coerce").dropna().to_numpy()
timestamps = np.sort(timestamps)

T_START = min(timestamps)
T_END = max(timestamps)
timestamps = timestamps[(timestamps >= T_START) & (timestamps <= T_END)]

duration = T_END - T_START

print("Number of events:", len(timestamps))
print("Observation duration:", duration)

binwidth = 500
binedges = np.arange(min(data['time']), max(data['time'])+binwidth, binwidth)

plt.figure(dpi=1200)
plt.hist(data['time'], bins=binedges)
#plt.hist(data_350640['groupNumber'])
plt.title('Event Counts Over Time')
plt.xlabel('Time')
plt.show()