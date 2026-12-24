> **For learning only. This is not dosing advice.** This project is being rebuilt this week, so parts of this page describe the old version.

# Drug Dosage Simulator

## 📌 Overview
Drug Dosage Simulator is a Python project that simulates drug concentration over time using dosage amount, dosing interval, and simulation duration.

## 🎯 Motivation & Problem Statement
Drug concentration changes continuously after each dose.  
This project models that behavior to show how dosing parameters affect concentration trends across time.

## 🏗️ Project Architecture
```mermaid
flowchart TD
    A[Input Parameters] --> B[Simulation Engine]
    B --> C[Time-step Concentration Update]
    C --> D[Concentration-Time Output]
    D --> E[Result Visualization]
```

## 🤖 Model & Methodology
The simulator:
1. Takes dosing parameters as input  
2. Iterates through time steps  
3. Applies dose events at scheduled intervals  
4. Updates concentration at each step using the implemented decay/elimination logic  
5. Returns concentration values for analysis/visualization  

## 🛠️ Tech Stack
- Python

## ⚡ Quick Start
```bash
git clone https://github.com/Anirudh2007/Drug_Dosage_Simulator.git
cd Drug_Dosage_Simulator
python -m venv .venv
```

Activate environment:

- **Windows**
```bash
.venv\Scripts\activate
```

- **macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies and run:
```bash
pip install -r requirements.txt
python main.py
```

## 📈 Results
The project outputs drug concentration trends over time based on selected dosing inputs.

## 🖥️ Usage
Run:
```bash
python main.py
```

Set dosing parameters in the script/input interface provided in the repository.

## 🔍 Project Walkthrough
Core workflow:
- Input collection
- Simulation loop
- Concentration update logic
- Output generation

## 🚀 Future Improvements
- Refactor into modular files (`src/`, `tests/`)
- Add input validation and error handling
- Add unit tests for simulation logic
- Add clearer output plots and summaries
- Add documentation for model assumptions

## 📚 Lessons Learned
- Building time-step simulation logic in Python
- Translating dosing rules into computational updates
- Structuring technical projects for clarity and reuse

## 📜 License
No license file is currently included.
