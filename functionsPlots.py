#!/usr/bin/env python3
#coding -*-coding:Utf-8 -*

# Import
import sys # basic files tools
import os
import matplotlib as mpl
from matplotlib import pyplot as plt
import numpy as np


def read_spectrumPhLAM(spectrum_name):
    with open('Spectra/' + spectrum_name, 'r') as spectrum_file:
        spectrum_lines = spectrum_file.read().splitlines()
        
    freq_list = []
    int_list = []    
    for i in range(len(spectrum_lines)):
        freq, int = spectrum_lines[i].split('\t')
        freq_list.append(float(freq.replace(',', '.')))
        int_list.append(float(int.replace(',', '.')))
    return freq_list, int_list

def read_spectrum_wavedata(lines):
    # Spectrum analyzer export: header with start/stop freq (Hz) and number of
    # points, then intensity columns only (dBm). First column = trace A.
    start = stop = None
    data = []
    in_data = False
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith('Trace,'):
            parts = lines[i + 1].split(',')
            start, stop = float(parts[1]), float(parts[2])
        elif line.startswith('Wave Data'):
            in_data = True
        elif in_data and line:
            data.append(float(line.split(',')[0]))

    intensity = np.array(data)
    freq = np.linspace(start, stop, len(intensity)) / 1e6  # Hz -> MHz
    return freq, intensity

def read_spectrum(spectrum_name):
    with open(spectrum_name, 'r', encoding='iso8859-15') as f:
        lines = f.read().splitlines()

    if lines and lines[0].startswith('Trace, Start Freq'):
        return read_spectrum_wavedata(lines)

    freq_list = []
    int_list = []

    # determine delimiter once from the first data line
    delim = None
    for line in lines[1:]:
        if len(line) > 1 and '#' not in line and 'survey' not in line and '!' not in line and 'frequency' not in line and 'Frequency' not in line and 'Spectrum' not in line and "dr" not in line and "freq" not in line:
            delim = ',' if ',' in line else None
            break

    for line in lines[1:]:
        if len(line) > 1 and '#' not in line and 'survey' not in line and '!' not in line and 'frequency' not in line and 'Frequency' not in line and 'Spectrum' not in line and "dr" not in line and "freq" not in line:
            if delim == ',':
                parts = line.split(',')
            else:
                parts = line.split()
            freq_list.append(float(parts[0]))
            if "old" in os.path.basename(spectrum_name):
                int_list.append(float(parts[2]))
            else:
                int_list.append(float(parts[1]))
            

    return np.array(freq_list), np.array(int_list)
    
def read_spectrum_dir(spectrum_name):
    with open('Spectra/' + spectrum_name, 'r', encoding='iso8859-15') as spectrum_file:
        spectrum_lines = spectrum_file.read().splitlines()
        
    
    freq_list = []
    int_list = []    
    for i in range(len(spectrum_lines)-1):
        if "#" not in spectrum_lines[i] and len(spectrum_lines[i])>0:
            print(spectrum_lines[i])
            if "," in spectrum_lines[-2]:
                freq = spectrum_lines[i].split(',')[0]
                int = spectrum_lines[i].split(',')[1]
            else:
                freq = spectrum_lines[i].split()[0]
                int = spectrum_lines[i].split()[1]      
            freq_list.append(float(freq))
            int_list.append(float(int))
    return freq_list, int_list
    
    
    
def read_spectrumCP(spectrum_name):
    with open(spectrum_name, 'r', encoding='iso8859-15') as spectrum_file:
        spectrum_lines = spectrum_file.read().splitlines()
        
    
    freq_list = []
    int_list = []    
    for i in range(31,len(spectrum_lines)-1):
        if len(spectrum_lines[i])>0:
            freq = spectrum_lines[i].split(',')[0]
            int = spectrum_lines[i].split(',')[1]     
            freq_list.append(float(freq))
            int_list.append(float(int))
    return freq_list, int_list
    
    
    
def read_spectrumIR(spectrum_name):
    with open(spectrum_name, 'r') as spectrum_file:
        spectrum_lines = spectrum_file.read().splitlines()
        
    
    freq_list = []
    int_list = []    
    for i in range(len(spectrum_lines)-1):
        if "#" not in spectrum_lines[i] and len(spectrum_lines[i])>0:
            if "," in spectrum_lines[-2]:
                freq = spectrum_lines[i].split(',')[0]
                int = spectrum_lines[i].split(',')[1]
            else:
                freq = spectrum_lines[i].split()[0]
                int = spectrum_lines[i].split()[1]      
            freq_list.append(float(freq))
            int_list.append(float(int))
    return freq_list, int_list
    
def read_spectrum4(spectrum_name):
    with open('Spectra/' + spectrum_name, 'r', encoding='iso8859-15') as spectrum_file:
        spectrum_lines = spectrum_file.read().splitlines()
        
    print(spectrum_name)
    
    freq_list = []
    int_list = []    
    for i in range(len(spectrum_lines)-1):
        if "#" not in spectrum_lines[i] and len(spectrum_lines[i])>0:
            if "," in spectrum_lines[-2]:
                freq = spectrum_lines[i].split(',')[0]
                int = spectrum_lines[i].split(',')[3]
            else:
                freq = spectrum_lines[i].split()[0]
                int = spectrum_lines[i].split()[3]      
            freq_list.append(float(freq))
            int_list.append(float(int))
    return freq_list, int_list
    
def read_spectrumCfA(spectrum_name):
    with open('Spectra/' + spectrum_name, 'r') as spectrum_file:
        spectrum_lines = spectrum_file.read().splitlines()
        
    if "," in spectrum_lines[-2]:
        separator = ','
    else:
        separator = ''
    
    freq_list = []
    int_list = []    
    for i in range(len(spectrum_lines)-1):
        freq, int1, int2 = spectrum_lines[i].split()
        freq_list.append(float(freq))
        int_list.append(float(int2))
    return freq_list, int_list

def read_cat(cat_file, f_min = 0, f_max=1e100):
    with open(cat_file, 'r') as catalog:
        catalog_lines = catalog.read().splitlines()
    
    cat_freq_list = []
    cat_int_list = []
    for i in range(len(catalog_lines)):
        if cat_file.split('.')[1]=='cat':  
            cat_freq = catalog_lines[i][0:13]
            #cat_int  = 10**float(catalog_lines[i][21:29])
            cat_int  = float(catalog_lines[i][21:30])
            
        elif cat_file.split('.')[1]=='par':
            #HITRAN file
            cat_freq = catalog_lines[i].split()[1]
            cat_int= catalog_lines[i].split()[2]
            
        if f_min < float(cat_freq) < f_max:
            cat_freq_list.append(float(cat_freq))
            cat_int_list.append(float(cat_int))
            
            print(cat_freq, cat_int)
    return(cat_freq_list, cat_int_list)

def read_cat_unc(cat_file, f_min = 0, f_max=1e10):
    with open(cat_file, 'r') as catalog:
        catalog_lines = catalog.read().splitlines()
    
    cat_freq_list = []
    cat_unc_list = []
    cat_int_list = []
    for i in range(len(catalog_lines)):          
        cat_freq = catalog_lines[i][0:13]
        cat_unc = catalog_lines[i][14:21]
        cat_int  = catalog_lines[i][21:29]
        
        if f_min < float(cat_freq) < f_max:
            cat_freq_list.append(float(cat_freq))
            cat_unc_list.append(float(cat_unc))
            cat_int_list.append(10**float(cat_int))

    return(cat_freq_list, cat_int_list, cat_unc_list)
    
def read_mrg(mrg_file):
    with open(mrg_file, 'r') as catalog:
        catalog_lines = catalog.read().splitlines()
    
    cat_freq_list = []
    cat_int_list = []
    obs_freq_list = []
    obs_int_list = []
    new_freq_list = []
    new_int_list = []
    for i in range(len(catalog_lines)):
        cat_freq = catalog_lines[i][0:13]
        cat_int  = catalog_lines[i][21:29]
        obs = catalog_lines[i][45:48]
        
        
        if (float(obs) < 0):
            obs_freq_list.append(float(cat_freq))
            obs_int_list.append(10**float(cat_int))
        elif (float(obs) > 0):
            cat_freq_list.append(float(cat_freq))
            cat_int_list.append(10**float(cat_int))
        else:
            new_freq_list.append(float(cat_freq))
            new_int_list.append(10**float(cat_int))
        
    return(cat_freq_list, cat_int_list,obs_freq_list, obs_int_list,new_freq_list, new_int_list)
