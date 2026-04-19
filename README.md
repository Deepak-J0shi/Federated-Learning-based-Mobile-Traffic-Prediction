---

# **Federated Learning-based Mobile Traffic Prediction**

A research-oriented implementation of **Federated Learning (FL)** for predicting mobile network traffic using distributed clients. The system evaluates multiple federated optimization strategies including **FedAvg, FedProx, and FedNova**, focusing on handling **non-IID data**, improving convergence, and preserving data privacy.

GitHub Repository: [https://github.com/Deepak-J0shi/Federated-Learning-based-Mobile-Traffic-Prediction](https://github.com/Deepak-J0shi/Federated-Learning-based-Mobile-Traffic-Prediction)

---

# **Table of Contents**

1. [Overview](#overview)
2. [Features](#features)
3. [Folder Structure](#folder-structure)
4. [How to Run Locally](#how-to-run-locally)

   * Setup
   * Training Execution
   * Result Generation
5. [Architecture & Design Decisions](#architecture--design-decisions)
6. [Federated Learning Algorithms](#federated-learning-algorithms)
7. [Data Distribution Strategy](#data-distribution-strategy)
8. [Training Pipeline](#training-pipeline)
9. [Challenges & Trade-Offs](#challenges--trade-offs)
10. [Performance & Evaluation](#performance--evaluation)
11. [Future Improvements](#future-improvements)

---

# **Overview**

This project implements a **privacy-preserving mobile traffic prediction system** using Federated Learning.

Instead of centralizing user data, the system:

* Distributes training across multiple simulated clients
* Aggregates model updates at a central server
* Preserves data locality while enabling collaborative learning

The project focuses on:

* Handling **non-IID client data**
* Comparing federated optimization algorithms
* Evaluating convergence and training stability

---

# **Features**

* Distributed training using simulated federated clients
* Implementation of multiple FL algorithms (FedAvg, FedProx, FedNova)
* Support for sequence models (RNN, GRU)
* CSV-based experiment logging
* Comparative performance analysis
* Modular and extensible training pipeline

---

# **Folder Structure**

```
Federated-Learning-based-Mobile-Traffic-Prediction/
│
├── compare_fedavg_fedprox.py          # Comparison: FedAvg vs FedProx
├── compare_fedavg_fednova.py          # Comparison: FedAvg vs FedNova
├── compare_fedprox_fednova_fedavg.py  # Comparison across all algorithms
│
├── create_splits.py                   # Data partitioning into clients
│
├── fednova_server.py                  # FedNova server-side aggregation
│
├── generate_csv_fedavg_fedprox_fednova.py   # CSV result generation
│
├── models/
│   ├── global_model.pth
│   ├── global_model_rnn.pth
│   ├── global_model_gru.pth
│
├── results/
│   ├── fedavg_results.csv
│   ├── results.zip
│
├── plots/
│   ├── plots.zip
│
├── requirements.txt
└── README.md
```

---

# **How to Run Locally**

---

## **1. Setup**

Clone the repository:

```bash
git clone https://github.com/Deepak-J0shi/Federated-Learning-based-Mobile-Traffic-Prediction.git
cd Federated-Learning-based-Mobile-Traffic-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## **2. Data Preparation**

Create federated client splits:

```bash
python create_splits.py
```

This step simulates distributed environments by partitioning the dataset across multiple clients.

---

## **3. Training Execution**

### **FedAvg vs FedProx**

```bash
python compare_fedavg_fedprox.py
```

### **FedAvg vs FedNova**

```bash
python compare_fedavg_fednova.py
```

### **All Algorithms Comparison**

```bash
python compare_fedprox_fednova_fedavg.py
```

---

## **4. Result Generation**

Generate consolidated CSV outputs:

```bash
python generate_csv_fedavg_fedprox_fednova.py
```

---

# **Architecture & Design Decisions**

The system follows a standard federated learning pipeline:

* **Client-side training** on local datasets
* **Server-side aggregation** of model updates
* Iterative communication rounds

Key design choices:

* PyTorch-based model implementation for flexibility
* Script-based experimentation for reproducibility
* CSV logging for analysis and visualization
* Separation of data preparation, training, and evaluation

---

## **System Workflow**

```mermaid
flowchart TD

A[Global Model Initialization] --> B[Distribute Model to Clients]

B --> C1[Client 1 Local Training]
B --> C2[Client 2 Local Training]
B --> C3[Client N Local Training]

C1 --> D[Send Updates]
C2 --> D
C3 --> D

D --> E[Server Aggregation (FedAvg / FedProx / FedNova)]

E --> F[Updated Global Model]

F --> B
```

---

# **Federated Learning Algorithms**

### **FedAvg**

* Baseline federated algorithm
* Aggregates weighted average of client updates
* Efficient but sensitive to non-IID data

---

### **FedProx**

* Introduces a proximal regularization term
* Stabilizes training across heterogeneous clients
* Improves convergence in real-world scenarios

---

### **FedNova**

* Normalizes client updates
* Reduces client drift
* Provides improved convergence consistency

---

# **Data Distribution Strategy**

The dataset is split into multiple client partitions to simulate real-world distributed systems.

Characteristics:

* Non-IID distribution across clients
* Varying data sizes per client
* Independent local training

This setup reflects practical scenarios such as:

* Different geographic regions
* Device-level data variations
* User-specific traffic patterns

---

# **Training Pipeline**

### **1. Data Splitting**

```python
create_splits()
```

---

### **2. Local Training**

Each client:

* Receives global model
* Trains on local dataset
* Sends updated weights

---

### **3. Aggregation**

Server aggregates updates using selected algorithm:

* FedAvg
* FedProx
* FedNova

---

### **4. Iteration**

Process repeats across multiple communication rounds until convergence.

---

# **Challenges & Trade-Offs**

### **1. Non-IID Data**

Client data heterogeneity affects convergence.

Trade-off:

* Realism vs training stability

---

### **2. Communication Overhead**

Frequent model updates increase communication cost.

Trade-off:

* Accuracy vs efficiency

---

### **3. Client Drift**

Clients diverge due to local updates.

Solution:

* FedProx, FedNova

---

### **4. Model Synchronization**

Ensuring consistent global updates is complex in asynchronous settings.

---

# **Performance & Evaluation**

Results are stored in CSV format and include:

* Training loss
* Convergence trends
* Algorithm comparison metrics

Plots (in `plots.zip`) visualize:

* Loss vs rounds
* Algorithm performance differences
* Stability across training

---

# **Future Improvements**

### **Short-term**

1. Add evaluation metrics (RMSE, MAE)
2. Introduce logging framework (TensorBoard)
3. Improve visualization pipeline

---

### **Medium-term**

4. Implement asynchronous federated learning
5. Add client sampling strategies
6. Optimize communication rounds

---

### **Long-term**

7. Integrate real-world telecom datasets
8. Deploy on edge devices
9. Add secure aggregation protocols
10. Extend to transformer-based architectures

---
