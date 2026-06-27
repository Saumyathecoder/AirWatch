# AirWatch

AirWatch is a Flask-based web application that leverages a trained Machine Learning model to predict air quality from environmental parameters. The application provides a simple web interface for users to input data and receive real-time predictions, making air quality assessment quick and accessible.

## Live Demo

**Application:** https://airwatch-2ma8.onrender.com/

---

## Features

- Predict air quality using a pre-trained Machine Learning model
- Clean and responsive web interface
- Fast inference using a serialized Scikit-learn model
- Flask-based backend with RESTful routing
- Easy local deployment and setup

---

## Technology Stack

| Category | Technologies |
|----------|--------------|
| Frontend | HTML5, CSS, Jinja2 Templates |
| Backend | Flask, Python |
| Machine Learning | Scikit-learn, Pandas, NumPy |
| Model Serialization | Joblib / Pickle |

---

## Project Structure

```text
AirWatch/
├── templates/
│   └── index.html
├── app.py
├── pred2.pkl
├── requirements.txt
└── .gitignore
```

---

## Installation

### Prerequisites

- Python 3.9 or later
- Git

### Clone the Repository

```bash
git clone https://github.com/Saumyathecoder/AirWatch.git
cd AirWatch
```

### Create a Virtual Environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Flask development server:

```bash
python app.py
```

The application will be available at:

```text
http://127.0.0.1:5000
```

---

## Dependencies

Major libraries used in this project include:

- Flask
- Scikit-learn
- Pandas
- NumPy
- Joblib

For the complete list of dependencies, refer to `requirements.txt`.

---

## Repository

```text
AirWatch/
├── templates/
├── app.py
├── pred2.pkl
├── requirements.txt
└── .gitignore
```

---

## Author

**Saumya Joshi**

GitHub: https://github.com/Saumyathecoder
````
