import numpy as np
from sklearn import datasets, preprocessing

# This dataset shape is N = 581012 row, d = 54 colums
# X = feature matrix with size 581012 x 54
# y = covertype, integer 1 ~ 7
X, y = datasets.fetch_covtype(data_home="./data", return_X_y=True, shuffle=True, random_state=45)

print(X[:10])
print(y[:10])

Xd_pool, Xq_pool = X[:-100], X[-100:]
scaler = preprocessing.MinMaxScaler()
X_db = scaler.fit_transform(Xd_pool)
X_queries = scaler.transform(Xq_pool)

print(X_db.min(), X_db.max())

# X_db = X_pool[:N, :d]
# Q = X_queries[:, :d] 

# Comparing metrics
# Time of computing using time.perf_counter() (more precise than time.time())
# Number of operations (3 type: number of calculation, heap operation and node visits)
# Accuracy and Distance Error between search result and ground truth, in 100 random search queries

# Evaluate the metrics using N = 100 / 500 / 1000 / 5000 / 10000 / 50000 / 100000 / ALL (if take too long for ALL, ignore it)
# Evaluate the metrics using first d = 2 / 4 / 8 / 16 / 32 / ALL features (for curse of dimensionality and input sensitivity)
# Evaluate the metrics using shuffle=True / False / rng.uniform

# REMEMBER to normalize features values, both algo use numpy for calculations to avoid hidden constants

# IF using same evaluation function together, keep your algorithm to this format
# def algo(X_db, X_queries) -> build_time, query_time, ops_count, results
# where X_db = the dataset X (N, d), X_queries = search targets (an array of 100 rows, each rows have len of d)
# build_time = (float) time to build prerequisites like trees if got, if dont have return 0
# query_time = (float) time to complete the 100 queries
# ops_count = (int) sum of operations completing the 100 queries
# result = search results, array of 100 rows, 54 columns