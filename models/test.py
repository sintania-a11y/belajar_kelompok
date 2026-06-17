import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv("data/Ecommerce_Customers.csv")

# Feature dan Target
X = df[
    [
        'Avg. Session Length',
        'Time on App',
        'Time on Website',
        'Length of Membership'
    ]
]

y = df['Yearly Amount Spent']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# Model
lr = LinearRegression()

lr.fit(X_train_scaled, y_train)

# Simpan model dan scaler
joblib.dump(lr, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Berhasil membuat model.pkl dan scaler.pkl")