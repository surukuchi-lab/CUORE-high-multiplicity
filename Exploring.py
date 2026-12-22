# %% [markdown]
### CUORE High Multiplicity Background Analysis

# %% [markdown]
#### Import packages

# %%
import numpy as np
import pandas as pd
from pathlib import Path
import glob
import os
import matplotlib.pyplot as plt

#from scipy.optimize import minimize
#from scipy.special import logsumexp

# %% [markdown]
#### Load data

# %%
directory = Path(r'C:/Users/embut/Documents/Pitt/SurukuchiResearch/CUORE-high-multiplicity/OutputFiles')

names = ['run','channel','time(s)','eventNumber','groupNumber','energy(keV)','isSignal','isPulser','rejectBadIntervals','badForAnalysis',
         'singleTrigger','numberOfPulses','timeStamp','riseTime(s)','decayTime(s)','delay(s)']

# The code below concatenated all run files (not in use)
#csv_files = glob.glob(os.path.join(directory, "*.csv"))
#data = pd.concat([pd.read_csv(file).assign(source_file=os.path.basename(file)) 
#                for file in csv_files], ignore_index=True)

# The code below sets up a dictionary with each run file as a seprate entry (in use)
data = {file.stem: pd.read_csv(file, names=names, header=0) for file in directory.glob("*.csv")}

# %% [markdown]
#### Group hits in a single run file by group number

# %%
# Convert columns to numerics
cols_to_convert = data['350562_data'].columns.drop('timeStamp')
data['350562_data'][cols_to_convert] = data['350562_data'][cols_to_convert].apply(pd.to_numeric, errors='coerce')
data['350562_data'] = data['350562_data'].replace([np.inf, -np.inf], np.nan)

# One representative timestamp per coincidence group
events = (data['350562_data'].groupby("groupNumber").agg(**{'time(s)':("time(s)", "median"), 'NumberOfHits':("eventNumber", "size"), 
                                                            'TotalEnergy(keV)':('energy(keV)', "sum"), 
                                                            'MeanEnergy(keV)':('energy(keV)', 'mean'), "MeanEnergyUnc(keV)":('energy(keV)', 'std'),
                                                            'DecayTime(s)':('decayTime(s)', "mean"),'DecayTimeUnc(s)':('decayTime(s)', 'std'),
                                                            'RiseTime(s)':('riseTime(s)', 'mean'), 'RiseTimeUnc(s)':('riseTime(s)', 'std')})
                                                            .reset_index().sort_values("time(s)"))

channel_popularity = (data['350562_data'].groupby("channel").agg(**{'NumberOfHits':("eventNumber", "size")}).reset_index().sort_values("NumberOfHits"))

N = len(events['time(s)'])
print("Number of physical events:", N)
print('\n')

events

# %%
sorted_by_group_350562 = pd.DataFrame(data['350562_data'].sort_values('groupNumber'))
sorted_by_group_350562.to_csv(r'C:/Users/embut/Documents/Pitt/SurukuchiResearch/CUORE-high-multiplicity/Run350562_SortedByGroup.csv', index=False, header=True)

# %%
#### Defining conditional event-time models (not in use)

# %% [raw]
'''
# Model:
# lambda(t) = exp(a0 + a1*x + a2*x^2 + ...)

# The constant intercept cancels when conditioning on the observed number of events.

def log_likelihood(params, degree):
    # This function tells us how likely a given mathematical model fits our data.
    # INPUTS:
    #       params: Coefficients of our polynomial
    #       degree: Degree of our polynomial
    # OUTPUTS:
    #       log-likelihood: Number describing how well a given model fits

    # Create polynomial coefficients.
    # The intercept is set to zero because it cancels out in the conditional likelihood.

    coefficients = np.zeros(degree + 1)

    if degree > 0:
        coefficients[1:] = params

    # Evaluate the model at every observed event time.
    # These values represent the log of the relative event rate at each observed timestamp.

    eta_events = np.polynomial.polynomial.polyval(x, coefficients)

    grid = np.linspace(0, 1, 2000)

    eta_grid = np.polynomial.polynomial.polyval(grid, coefficients)

    # Numerically calculate the log of the integrated relative event rate.

    log_integral = (logsumexp(eta_grid) - np.log(len(grid)))

    # Calculate the conditional log-likelihood.

    return np.sum(eta_events) - N * log_integral
'''

# %% [markdown]
### Plot stuff

# %% [markdown]
# Number of hits over time

# %%
#groupbins = np.arange(min(data['350562_data']['groupNumber']), max(data['350562_data']['groupNumber'])+2)

binwidth = 500
timebins = np.arange(min(data['350562_data']['time(s)']), max(data['350562_data']['time(s)'])+binwidth, binwidth)

plt.figure(figsize=(7,5))#, dpi=1200)
plt.hist(data['350562_data']['time(s)'], bins=timebins, color='green')
plt.title('Number of Hits Over Time from Run 350562')
plt.xlabel('Time (s)')
plt.ylabel('Number of Hits')
#plt.show()

# %% [markdown]
# Number of hits per channel

# %%
channelbins = np.arange(min(data['350562_data']['channel']), max(data['350562_data']['channel'])+1)

plt.figure(figsize=(7,5))#, dpi=1200)
plt.hist(data['350562_data']['channel'], bins=channelbins, color='green')
plt.title('Number of Hits Per Channel from Run 350562')
plt.xlabel('Channel Number')
plt.ylabel('Number of Hits')
#plt.show()

# %% [markdown]
# Hits and total energy by group number

# %%
barwidth = 0.3

fig, ax1 = plt.subplots(figsize=(8,5))

ax1.bar(events['groupNumber']+(barwidth/2), events['NumberOfHits'], width=barwidth, color='rebeccapurple')
ax1.set_xlabel('Group Number')
ax1.set_ylabel('Number of Hits', color='rebeccapurple')
ax1.set_title('Hits and Total Energy by Group Number for Run 350562')
ax1.tick_params(axis='y', labelcolor='rebeccapurple')

ax2 = ax1.twinx()

ax2.bar(events['groupNumber']-(barwidth/2), events['TotalEnergy(keV)'] / (10**3), width=barwidth, color='maroon')
ax2.set_ylabel('Total Deposited Energy (MeV)', color='maroon')
ax2.tick_params(axis='y', labelcolor='maroon')

fig.tight_layout()
plt.show()

# %% [markdown]
# Rise and Decay Times

# %%
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.title('Rise and Decay Times by Hit')
plt.xlabel('Rise Time (s)')
plt.ylabel('Decay Time (s)')
plt.scatter(data['350562_data']['riseTime(s)'], data['350562_data']['decayTime(s)'], color='rebeccapurple', marker='.')
plt.grid()

plt.subplot(1,2,2)
plt.title('Rise and Decay Times by Group')
plt.xlabel('Rise Time (s)')
plt.ylabel('Decay TIme (s)')
plt.errorbar(events['RiseTime(s)'], events['DecayTime(s)'], xerr=events['RiseTimeUnc(s)'],
             yerr=events['DecayTimeUnc(s)'], fmt='.', color='maroon')
plt.xlim(left=0)
plt.ylim(bottom=0)
plt.grid()

# %% [markdown]
# Total versus Mean Energy by Group

# %%
plt.title('Energy Deposited by Group')
plt.xlabel('Total Energy Deposited (MeV)')
plt.ylabel('Mean Energy Deposited (keV)')
plt.errorbar(events['TotalEnergy(keV)']/10**3, events['MeanEnergy(keV)'], yerr=events['MeanEnergyUnc(keV)'],
             fmt='.', color='maroon')
plt.ylim(bottom=0)
plt.grid()

# %%
