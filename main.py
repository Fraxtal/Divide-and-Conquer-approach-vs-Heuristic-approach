import csv
import numpy as np
from sklearn import datasets, preprocessing
from heuristic import heuristic_path_search

# Comparing metrics
# Time of computing using time.perf_counter() (more precise than time.time())
# Number of operations (3 type: number of calculation, heap operation and node visits)
# Accuracy and Distance Error between search result and ground truth, in 100 random search queries

# Evaluate the metrics using N = 100 / 500 / 1000 / 5000 / 10000 / 50000 / 100000 / ALL (if take too long for ALL, ignore it)
# Evaluate the metrics using first d = 2 / 4 / 8 / 10 / 16 / 32 / ALL features (for curse of dimensionality and input sensitivity)
# Evaluate the metrics using shuffle=True / False / rng.uniform

# REMEMBER to normalize features values, both algo use numpy for calculations to avoid hidden constants

# IF using same evaluation function together, keep your algorithm to this format
# def algo(X_db, X_queries) -> build_time, query_time, ops_count, results
# where X_db = the dataset X (N, d), X_queries = search targets (an array of 100 rows, each rows have len of d)
# build_time = (float) time to build prerequisites like trees if got, if dont have return 0
# query_time = (float) time to complete the 100 queries
# ops_count = (int) sum of operations completing the 100 queries
# result = search results, array of 100 node indices in X_db
def get_ground_truth(X_db, X_queries):
	res = []
	for q in X_queries:
		res.append(np.argmin(np.sum((X_db - q) ** 2, axis=1)))
	return res

def evaluate(X_db, X_queries, exp_name: str):
	N, d, Q = len(X_db), len(X_db[0]), len(X_queries)
	gt = get_ground_truth(X_db, X_queries)
	gt_dists = np.linalg.norm(X_db[gt] - X_queries, axis=1)

	algos = [
		("NSW_Heuristic", heuristic_path_search),
		# PUT UR ALGO HERE
		# ("DnC_Algo", dnc_search),
	]

	for name, algo in algos:
		report = algo(X_db, X_queries)
		res = report[3]
		res_dists = np.linalg.norm(X_db[res] - X_queries, axis=1)
		acc = np.mean(np.isclose(res_dists, gt_dists, atol=1e-9))
		dist_err = np.mean(res_dists - gt_dists)

		with open("results.csv", "a", newline="", encoding="utf-8") as f:
			writer = csv.writer(f)
			writer.writerow([name, exp_name, N, d, Q, acc, dist_err, report[0], report[1], report[2]])

		print('─' * 40)
		print(f"{name} path results (N = {N}, d = {d}, Q = {Q}): ")
		print(f"Accuracy: {acc:.4f}")
		print(f"Averaged Distance Error: {dist_err:.4f}")
		print(f"Build Time: {report[0]:.4f}s | Query Time: {report[1]:.4f}s | Number of Operations: {report[2]:,}")
		print('─' * 40)


def print_title(title: str):
	print('─' * 40)
	print(title)
	print('─' * 40)

if __name__ == "__main__":
	# This dataset shape is N = 581012 row, d = 54 colums
	# X = feature matrix with size 581012 x 54
	X, _ = datasets.fetch_covtype(data_home="./data", return_X_y=True, shuffle=True, random_state=45)

	Xd_pool, Xq_pool = X[:-100], X[-100:]
	scaler = preprocessing.MinMaxScaler()
	X_db = scaler.fit_transform(Xd_pool)
	X_queries = scaler.transform(Xq_pool)

	with open("results.csv", "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["algo", "exp", "N", "d", "Q", "acc", "dist_err", "build_time", "query_time", "ops"])

	eN = [100, 500, 1000, 5000, 10000, 50000, 100000, len(X_db)]
	ed = [2, 4, 8, 10, 16, 32, len(X_db[0])]
	print_title("Evaluation with different size of dataset (N)")
	for n in eN:
		evaluate(X_db[:n, :10], X_queries[:, :10], "exp1_N")

	print_title("Evaluation with different number of columns (d)")
	for d in ed:
		evaluate(X_db[:10000, :d], X_queries[:, :d], "exp2_d")

	sub = X_db[:10000, :10]
	print_title("Evaluation with 10000 row, 10 columns shuffled dataset")
	evaluate(sub, X_queries[:, :10], "exp3_shuffled")

	print_title("Evaluation with 10000 row, 10 columns sorted dataset")
	sub_sorted = sub[np.argsort(sub[:, 0])]
	evaluate(sub_sorted, X_queries[:, :10], "exp3_sorted")

	print_title("Evaluation with 10000 row, 10 columns inversed sorted dataset")
	evaluate(sub_sorted[::-1], X_queries[:, :10], "exp3_inv_sorted")

	print_title("Evaluation with 10000 row, 10 columns unshuffled dataset")
	X, _ = datasets.fetch_covtype(data_home="./data", return_X_y=True, shuffle=False, random_state=45)
	rng = np.random.default_rng(45)
	X = X[:10100]
	q_idx = rng.choice(len(X), size=100, replace=False)
	mask = np.ones(len(X), dtype=bool)
	mask[q_idx] = False
	Xd_pool, Xq_pool = X[mask], X[q_idx]
	X_db = scaler.fit_transform(Xd_pool)
	X_queries = scaler.transform(Xq_pool)
	evaluate(X_db[:10000, :10], X_queries[:, :10], "exp3_unshuffled")

	print_title("Evaluation with 10000 row, 10 columns high-entropy uniform dataset")
	X_db_uni = rng.uniform(0, 1, size=(10000, 10))
	X_q_uni = rng.uniform(0, 1, size=(100, 10))
	evaluate(X_db_uni, X_q_uni, "exp3_uniform")