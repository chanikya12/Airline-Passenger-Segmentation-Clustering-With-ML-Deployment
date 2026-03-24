from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, RobustScaler

app = Flask(__name__)

# Load the saved model
model = pickle.load(open('air_clean.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect input values from form
        asia            = float(request.form['Asia'])
        australia       = float(request.form['Australia'])
        canada          = float(request.form['Canada'])
        central_america = float(request.form['Central_America'])
        europe          = float(request.form['Europe'])
        mexico          = float(request.form['Mexico'])
        middle_east     = float(request.form['Middle_East'])
        south_america   = float(request.form['South_America'])
        us              = float(request.form['US'])

        # Create input array
        input_data = np.array([[asia, australia, canada, central_america,
                                 europe, mexico, middle_east, south_america, us]])

        # Transform input
        pt = pickle.load(open('pt.pkl', 'rb'))
        scaler = pickle.load(open('scaler.pkl', 'rb'))

        input_transformed = scaler.transform(pt.transform(input_data))
        
        

        # Predict cluster
        cluster = model.predict(input_transformed)[0]

        # Cluster labels mapping
        cluster_labels = {
            0 : "European Carriers",
            1 : "US West Coast Carriers",
            2 : "Asian Carriers",
            3 : "US Domestic Carriers",
            4 : "Middle East Premium Carriers",
            5 : "Central American Carriers",
            6 : "South American Carriers",
            7 : "Mega Hub Carriers",
            8 : "Oceania Carriers",
            9 : "Mexican Carriers",
            10: "Canadian Carriers",
            11: "Ground Service Companies",
            12: "Large US + Asia Carriers"
        }

        label  = cluster_labels.get(cluster, f"Cluster {cluster}")
        result = f"Cluster {cluster} — {label}"

        return render_template('index.html', prediction=result)

    except Exception as e:
        return render_template('index.html', prediction=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)

