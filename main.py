import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Generate synthetic user history data
def generate_synthetic_data(num_users=100, num_products=50, history_length=10):
    data = []
    for user_id in range(num_users):
        purchase_history = np.random.choice(num_products, size=np.random.randint(0, history_length), replace=True)
        browse_history = np.random.choice(num_products, size=np.random.randint(0, history_length), replace=True)
        for product_id in range(num_products):
            # Create features: count of purchases and browses for each product
            purchase_count = np.sum(purchase_history == product_id)
            browse_count = np.sum(browse_history == product_id)
            # Target: whether the user eventually purchased the product (1) or not (0)
            target = 1 if product_id in purchase_history else 0
            data.append([user_id, product_id, purchase_count, browse_count, target])
    df = pd.DataFrame(data, columns=['user_id', 'product_id', 'purchase_count', 'browse_count', 'target'])
    return df

# Create the synthetic dataset
df = generate_synthetic_data()

# Prepare the data for the model
X = df[['user_id', 'product_id', 'purchase_count', 'browse_count']]
y = df['target']

# Scale numerical features
scaler = StandardScaler()
X[['purchase_count', 'browse_count']] = scaler.fit_transform(X[['purchase_count', 'browse_count']])

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(input_dim=len(df['user_id'].unique()), output_dim=8, input_length=4), #embedding layer for user_id
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid') # Output layer for binary classification
])

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Example usage: Recommend products for a specific user
def recommend_products(user_id, model, df, top_n=5):
    # Create a dataframe with all products for the given user
    all_products = pd.DataFrame({'product_id': range(len(df['product_id'].unique()))})
    all_products['user_id'] = user_id
    all_products['purchase_count'] = 0
    all_products['browse_count'] = 0

    # Scale numerical features
    all_products[['purchase_count', 'browse_count']] = scaler.transform(all_products[['purchase_count', 'browse_count']])

    # Predict probabilities for all products
    predictions = model.predict(all_products)
    all_products['predicted_probability'] = predictions

    # Get the top N products with the highest predicted probabilities
    top_products = all_products.nlargest(top_n, 'predicted_probability')

    return top_products['product_id'].tolist()

# Example: Recommend products for user 0
user_id_to_recommend = 0
recommended_products = recommend_products(user_id_to_recommend, model, df)
print(f"Recommended products for user {user_id_to_recommend}: {recommended_products}")