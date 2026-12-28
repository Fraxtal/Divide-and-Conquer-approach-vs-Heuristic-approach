import numpy as np
import heapq
import time

def greedy_best_first(
	X_db,
	graph,
	query,
	entry,
	ef: int = 16
):
	if len(X_db) == 0:
		return ([], 0, 0, 0)

	def get_dist(entry, target):
		return np.sum((target - entry) ** 2, axis=1)
	d0 = float(np.sum((X_db[entry] - query) ** 2))
	
	visited = {entry}
	candidates = [(d0, entry)]
	results = [(-d0, entry)]
	dist_calcs, heap_ops, node_visits = 1, 0, 0

	while candidates:
		curr_dist, curr_node = heapq.heappop(candidates)
		heap_ops += 1

		# break the loop when nearest candidates is further than furthest result nodes
		if len(results) >= ef and curr_dist > -results[0][0]:
			break

		node_visits += 1
		unvisited = [n for n in graph[curr_node] if n not in visited]
		if not unvisited:
			continue

		new_dist = get_dist(X_db[unvisited], query)
		dist_calcs += len(unvisited)

		visited.update(unvisited)

		for n_dist, n in zip(new_dist, unvisited):
			if len(results) < ef or n_dist < -results[0][0]:
				heapq.heappush(candidates, (float(n_dist), n))
				if len(results) == ef:
					heapq.heapreplace(results, (float(-n_dist), n))
				else:
					heapq.heappush(results, (float(-n_dist), n))
				heap_ops += 2

	sorted_res = sorted((-neg_dist, n) for neg_dist, n in results)
	return (sorted_res, dist_calcs, heap_ops, node_visits)

def build_graph(
	X_db,
	M: int = 8,
	ef_construction: int = 16
):
	N = len(X_db)
	graph = [[] for _ in range(N)]
	ef = ef_construction if ef_construction >= M else M

	for i in range(N):
		if i <= M:
			for j in range(i):
				graph[i].append(j)
				graph[j].append(i)
			continue
		sorted_res, _, _, _ = greedy_best_first(X_db, graph, query=X_db[i], entry=0, ef=ef)
		for _, n in sorted_res[:M]:
			graph[i].append(n)
			graph[n].append(i)

	return graph

def heuristic_path_search(
	X_db,
	X_queries,
	M: int = 8,
	ef_construction: int = 16,
	ef_search: int = 16
):
	dist_calcs, heap_ops, node_visits = 0, 0, 0
	res = []
	start = time.perf_counter()
	graph = build_graph(X_db, M, ef_construction)
	build_end = time.perf_counter()

	for q in X_queries:
		sorted_res, dc, ho, nv = greedy_best_first(X_db, graph, q, 0, ef_search)
		dist_calcs += dc
		heap_ops += ho
		node_visits += nv
		res.append(sorted_res[0][1])
	query_end = time.perf_counter()

	# print(f"Distance Calculations: {dist_calcs} times")
	# print(f"Heap Operations: {heap_ops} times")
	# print(f"Node Visits: {node_visits} times")

	return (build_end - start), (query_end - build_end), (dist_calcs + heap_ops + node_visits), res