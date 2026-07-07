import pickle
import numpy as np

model = pickle.load(open("models/linear_regression.pkl", "rb"))

sample_data = np.array([[7420, 4, 2, 3, 2]])

prediction = model.predict(sample_data)

print("Predicted Price:", prediction[0])