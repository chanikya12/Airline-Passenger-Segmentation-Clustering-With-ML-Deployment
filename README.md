✈️ End-to-End Airline Passenger Segmentation using ML

📌 Project Overview

This project focuses on *segmenting airline passengers and routes* using advanced clustering techniques. The goal is to uncover meaningful patterns in air traffic data to improve *business decision-making, revenue optimization, and customer experience*.

The solution follows the *CRISP-ML(Q) framework* and includes everything from data preprocessing to model deployment using a Flask web application.

---

🎯 Business Objective

* Identify customer and route segments
* Improve operational efficiency
* Enable targeted marketing strategies
* Increase sales and revenue

---

📊 Dataset

* *AirTraffic Passenger Statistics Dataset*
* Contains information about:

  * Airlines
  * Regions (GEO)
  * Terminals
  * Passenger Count
  * Activity Period

---

⚙️ Project Workflow

1. Data Preprocessing

* Handling missing values
* Removing duplicates
* Feature engineering (Year, Month extraction)
* Encoding categorical variables
* Outlier treatment using IQR method
* Scaling using:

  * PowerTransformer
  * RobustScaler

---

2. Exploratory Data Analysis (EDA)

* Univariate Analysis
* Bivariate Analysis
* Visualization of passenger trends and patterns

---

### 3. Model Building

Applied and compared multiple clustering algorithms:

* *KMeans Clustering*
* *DBSCAN Clustering*
* *Hierarchical Clustering*

---

### 4. Model Evaluation

* Elbow Method (WCSS)
* Silhouette Score

📌 *Final Model Performance:*

* Silhouette Score: *0.82*
* Optimal Clusters: *8*

---

5. Cluster Insights

Identified meaningful segments such as:

* European Carriers
* US Domestic Carriers
* Asian Carriers
* Middle East Premium Carriers
* South American Carriers
* And more...

---

💡 Business Impact

* 📈 Expected *10–12% increase in sales*
* 💰 *8%+ revenue growth*
* 🎯 Better customer targeting
* ⚙️ Improved resource allocation
* 😊 Enhanced customer satisfaction

---

🌐 Deployment (Flask App)

* Built a *Flask web application* for real-time predictions
* Users can input airline-related data
* System predicts cluster category instantly

▶️ How to Run the App

bash
Clone the repository
git clone https://github.com/your-username/your-repo-name.git

Navigate to project folder
cd your-repo-name

Install dependencies
pip install -r requirements.txt

Run the Flask app
python app.py


Then open:
👉 http://127.0.0.1:5000/

---

 🛠️ Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib & Seaborn
* Flask

---

 📂 Project Structure


├── app.py
├── air_clean.pkl
├── scaler.pkl
├── pt.pkl
├── templates/
│   └── index.html
├── static/
├── notebooks/
├── README.md


---

## 🚀 Key Highlights

✔️ End-to-End ML Pipeline
✔️ Real-world Business Problem
✔️ Multiple Clustering Techniques
✔️ Model Deployment with Flask
✔️ Actionable Business Insights

---

## 📬 Future Improvements

* Deploy on cloud (AWS / Render / Heroku)
* Add interactive dashboard (Streamlit / Power BI)
* Automate pipeline with CI/CD

---

## 🙌 Acknowledgment

This project was developed as part of a data science learning journey focusing on real-world problem solving using machine learning.

---

## 📢 Connect with Me

If you liked this project or have opportunities, feel free to connect!
🔗 LinkedIn: p-chanikya
