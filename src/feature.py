import json
from abc import ABCMeta, abstractmethod
from query_embedding import QueryEmbeddingGenerator
import numpy as np
from config import DB, API_KEY, EMBEDDING_BACKEND, LOCAL_EMBEDDING_MODEL

FEATURE_LIST = ['Node Type', 'Startup Cost',
                'Total Cost', 'Plan Rows', 'Plan Width']
LABEL_LIST = ['Actual Startup Time', 'Actual Total Time']

UNKNOWN_OP_TYPE = "Unknown"
SCAN_TYPES = ["Seq Scan", "Index Scan", "Index Only Scan", 'Bitmap Heap Scan']
JOIN_TYPES = ["Nested Loop", "Hash Join", "Merge Join"]
OTHER_TYPES = ['Bitmap Index Scan']

if DB == "stats":
    OP_TYPES = [UNKNOWN_OP_TYPE, "Hash", "Materialize", "Sort", "Aggregate", "Incremental Sort", "Limit", "Subquery Scan"] \
        + SCAN_TYPES + JOIN_TYPES + OTHER_TYPES
else:
    OP_TYPES = [UNKNOWN_OP_TYPE, "Hash", "Materialize", "Sort", "Aggregate", "Incremental Sort", "Limit", "Subquery Scan", "Group"] \
        + SCAN_TYPES + JOIN_TYPES + OTHER_TYPES

def json_str_to_json_obj(json_data):
    if isinstance(json_data, list):
        json_obj = json_data[0]
        return json_obj
    
    json_obj = json.loads(json_data)
    if type(json_obj) == list:
        assert len(json_obj) == 1
        json_obj = json_obj[0]
        assert type(json_obj) == dict
    return json_obj


class FeatureGenerator():

    def __init__(self) -> None:
        self.normalizer = None
        self.feature_parser = None

    def fit(self, trees):
        exec_times = []
        startup_costs = []
        total_costs = []
        rows = []
        input_relations = set()
        rel_type = set()

        def recurse(n):
            startup_costs.append(n["Startup Cost"])
            total_costs.append(n["Total Cost"])
            rows.append(n["Plan Rows"])
            rel_type.add(n["Node Type"])
            if "Relation Name" in n:
                # base table
                input_relations.add(n["Relation Name"])

            if "Plans" in n:
                for child in n["Plans"]:
                    recurse(child)

        for tree in trees:
            json_obj = json_str_to_json_obj(tree)
            if "Execution Time" in json_obj:
                exec_times.append(float(json_obj["Execution Time"]))
            recurse(json_obj["Plan"])

        startup_costs = np.array(startup_costs)
        total_costs = np.array(total_costs)
        rows = np.array(rows)

        startup_costs = np.log(startup_costs + 1)
        total_costs = np.log(total_costs + 1)
        rows = np.log(rows + 1)

        startup_costs_min = np.min(startup_costs)
        startup_costs_max = np.max(startup_costs)
        total_costs_min = np.min(total_costs)
        total_costs_max = np.max(total_costs)
        rows_min = np.min(rows)
        rows_max = np.max(rows)

        if len(exec_times) > 0:
            exec_times = np.array(exec_times)
            exec_times = np.log(exec_times + 1)
            exec_times_min = np.min(exec_times)
            exec_times_max = np.max(exec_times)
            self.normalizer = Normalizer(
                {"Execution Time": exec_times_min, "Startup Cost": startup_costs_min,
                 "Total Cost": total_costs_min, "Plan Rows": rows_min},
                {"Execution Time": exec_times_max, "Startup Cost": startup_costs_max,
                 "Total Cost": total_costs_max, "Plan Rows": rows_max})
        else:
            self.normalizer = Normalizer(
                {"Startup Cost": startup_costs_min,
                 "Total Cost": total_costs_min, "Plan Rows": rows_min},
                {"Startup Cost": startup_costs_max,
                 "Total Cost": total_costs_max, "Plan Rows": rows_max})
        self.feature_parser = AnalyzeJsonParser(self.normalizer, list(input_relations))

    def transform(self, trees):
        if self.feature_parser is None:
            self.feature_parser = AnalyzeJsonParser(self.normalizer, [])

        local_features = []
        y = []
        for tree in trees:
            json_obj = json_str_to_json_obj(tree)
            if type(json_obj["Plan"]) != dict:
                json_obj["Plan"] = json.loads(json_obj["Plan"])
            local_feature = self.feature_parser.extract_feature(
                json_obj["Plan"])
            local_features.append(local_feature)

            if "Execution Time" in json_obj:
                label = float(json_obj["Execution Time"])
                if self.normalizer.contains("Execution Time"):
                    label = self.normalizer.norm(label, "Execution Time")
                y.append(label)
            else:
                y.append(None)
        return local_features, y


class SampleEntity():
    def __init__(self, node_type: np.ndarray, startup_cost: float, total_cost: float,
                 rows: float, width: int,
                 left, right,
                 startup_time: float, total_time: float,
                 input_tables: list, encoded_input_tables: list,
                 operator_embedding: np.ndarray) -> None:
        self.node_type = node_type
        self.startup_cost = startup_cost
        self.total_cost = total_cost
        self.rows = rows
        self.width = width
        self.left = left
        self.right = right
        self.startup_time = startup_time
        self.total_time = total_time
        self.input_tables = input_tables
        self.encoded_input_tables = encoded_input_tables
        self.operator_embedding = operator_embedding

    def __str__(self):
        return "{%s, %s, %s, %s, %s, [%s], [%s], %s, %s, [%s], [%s]}" % (self.node_type,
                                                                        self.startup_cost, self.total_cost, self.rows,
                                                                        self.width, self.left, self.right,
                                                                        self.startup_time, self.total_time,
                                                                        self.input_tables, self.encoded_input_tables,
                                                                        self.operator_embedding)

    def get_feature(self):
        base_features = np.concatenate([
            self.node_type,
            np.array(self.encoded_input_tables),
            np.array([self.width])
        ])
        return np.concatenate([base_features, self.operator_embedding])

    def get_left(self):
        return self.left

    def get_right(self):
        return self.right

    def subtrees(self):
        trees = []
        trees.append(self)
        if self.left is not None:
            trees += self.left.subtrees()
        if self.right is not None:
            trees += self.right.subtrees()
        return trees


class Normalizer():
    def __init__(self, mins: dict, maxs: dict) -> None:
        self._mins = mins
        self._maxs = maxs

    def norm(self, x, name):
        if name not in self._mins or name not in self._maxs:
            raise Exception("fail to normalize " + name)

        return (np.log(x + 1) - self._mins[name]) / (self._maxs[name] - self._mins[name])

    def inverse_norm(self, x, name):
        if name not in self._mins or name not in self._maxs:
            raise Exception("fail to inversely normalize " + name)
    
        return np.exp((x * (self._maxs[name] - self._mins[name])) + self._mins[name]) - 1

    def contains(self, name):
        return name in self._mins and name in self._maxs


class FeatureParser(metaclass=ABCMeta):

    @abstractmethod
    def extract_feature(self, json_data) -> SampleEntity:
        pass

class OperatorInfoExtractor:
    def extract_scan_info(self, json_rel):
        info = []
        if 'Filter' in json_rel:
            info.append(f"Filter: {json_rel['Filter']}")
        if 'Index Cond' in json_rel:
            info.append(f"Index Cond: {json_rel['Index Cond']}")
        if 'Recheck Cond' in json_rel:
            info.append(f"Recheck Cond: {json_rel['Recheck Cond']}")

        if 'Relation Name' in json_rel:
            info.append(f"Table: {json_rel['Relation Name']}")
        if 'Index Name' in json_rel:
            info.append(f"Index: {json_rel['Index Name']}")
        return info

    def extract_join_info(self, json_rel):
        info = []
        if 'Hash Cond' in json_rel:
            info.append(f"Join Cond: {json_rel['Hash Cond']}")
        if 'Merge Cond' in json_rel:
            info.append(f"Merge Cond: {json_rel['Merge Cond']}")
        if 'Join Filter' in json_rel:
            info.append(f"Join Filter: {json_rel['Join Filter']}")

        if 'Join Type' in json_rel:
            info.append(f"Join Type: {json_rel['Join Type']}")  # Inner/Left/Right/Full
        if 'Inner Unique' in json_rel:
            info.append(f"Inner Unique: {json_rel['Inner Unique']}") # True/False
        return info

    def extract_agg_info(self, json_rel):
        info = []
        if 'Group Key' in json_rel:
            info.append(f"Group Key: {json_rel['Group Key']}")
        if 'Strategy' in json_rel:
            info.append(f"Strategy: {json_rel['Strategy']}")
        if 'Filter' in json_rel:
            info.append(f"Filter: {json_rel['Filter']}")
        if 'Subplan Name' in json_rel:
            info.append(f"Subplan Name: {json_rel['Subplan Name']}")
        return info

    def extract_sort_info(self, json_rel):
        info = []
        if 'Sort Key' in json_rel:
            info.append(f"Sort Key: {json_rel['Sort Key']}")
        if 'Sort Method' in json_rel:
            info.append(f"Sort Method: {json_rel['Sort Method']}")  # quicksort/external sort等
        return info

    def extract_operator_info(self, json_rel):
        node_type = json_rel['Node Type']
        info = []
        
        if node_type in SCAN_TYPES:
            info.extend(self.extract_scan_info(json_rel))
        elif node_type in JOIN_TYPES:
            info.extend(self.extract_join_info(json_rel))
        elif node_type in ["Aggregate"]:
            info.extend(self.extract_agg_info(json_rel))
        elif node_type in ["Sort", "Incremental Sort"]:
            info.extend(self.extract_sort_info(json_rel))
            
        return " | ".join(info) if info else ""

class OperatorEmbedding:   
    def __init__(self, api_key):
        self.llm_client = QueryEmbeddingGenerator(
            api_key=api_key,
            backend=EMBEDDING_BACKEND,
            local_model_name=LOCAL_EMBEDDING_MODEL,
        )
        self.cache_file = DB + "_operator_embeddings_cache.json"
        
    def get_embedding(self, operator_info: str) -> np.ndarray:
        if not operator_info:
            return np.zeros(512)
            
        try:
            embedding = self.llm_client.get_embedding(
                operator_info,
                cache_file=self.cache_file
            )
            return np.array(embedding)
        except Exception as e:
            print(f"Warning: Failed to get embedding for: {operator_info}")
            print(f"Error: {e}")
            return np.zeros(512)

class AnalyzeJsonParser(FeatureParser):
    def __init__(self, normalizer: Normalizer, input_relations: list) -> None:
        self.normalizer = normalizer
        self.input_relations = input_relations
        self.info_extractor = OperatorInfoExtractor()
        self.embedder = OperatorEmbedding(api_key=API_KEY)
    
    def extract_feature(self, json_rel) -> SampleEntity:
        left = None
        right = None
        input_relations = []

        if 'Plans' in json_rel:
            children = json_rel['Plans']
            # 分离InitPlan和主要节点
            init_plans = [child for child in children if child.get('Parent Relationship') == 'InitPlan']
            main_plans = [child for child in children if child.get('Parent Relationship') != 'InitPlan']

            if len(init_plans) > 0 and len(main_plans) > 0:
                # 先处理主节点的子节点
                main_node_left = None
                main_node_right = None
                if len(main_plans) >= 1:
                    main_node_left = self.extract_feature(main_plans[0])
                if len(main_plans) >= 2:
                    main_node_right = self.extract_feature(main_plans[1])
                else:
                    main_node_right = SampleEntity(op_to_one_hot(UNKNOWN_OP_TYPE), 0, 0, 0, 0,
                                        None, None, 0, 0, [], self.encode_relation_names([]),
                                        np.zeros(512))
                
                # 创建主节点
                main_node = SampleEntity(
                    op_to_one_hot(json_rel['Node Type']),
                    None, None,  # startup_cost, total_cost
                    self.normalizer.norm(float(json_rel['Plan Rows']), 'Plan Rows'),
                    int(json_rel['Plan Width']),
                    main_node_left, main_node_right,
                    None, None,  # startup_time, total_time
                    input_relations + (main_node_left.input_tables if main_node_left else []) + 
                    (main_node_right.input_tables if main_node_right else []),
                    self.encode_relation_names([]),
                    self.embedder.get_embedding(self.info_extractor.extract_operator_info(json_rel))
                )

                # 处理InitPlan作为左子树
                init_node = self.extract_feature(init_plans[0])
                
                # 创建并返回虚拟根节点，左子树是InitPlan，右子树是主节点
                return SampleEntity(
                    op_to_one_hot(UNKNOWN_OP_TYPE),
                    0, 0, 0, 0,
                    init_node, main_node,
                    0, 0,
                    input_relations + init_node.input_tables + main_node.input_tables,
                    self.encode_relation_names(input_relations + init_node.input_tables + main_node.input_tables),
                    np.zeros(512)
                )
            
            # 如果只有主要节点（没有InitPlan）
            elif len(main_plans) > 0:
                left = self.extract_feature(main_plans[0])
                input_relations += left.input_tables

                if len(main_plans) == 2:
                    right = self.extract_feature(main_plans[1])
                    input_relations += right.input_tables
                else:
                    right = SampleEntity(op_to_one_hot(UNKNOWN_OP_TYPE), 0, 0, 0, 0,
                                        None, None, 0, 0, [], self.encode_relation_names([]),
                                        np.zeros(512))


        # 提取算子信息并获取嵌入
        operator_info = self.info_extractor.extract_operator_info(json_rel)
        operator_embedding = self.embedder.get_embedding(operator_info)
        
        node_type = op_to_one_hot(json_rel['Node Type'])
        # startup_cost = self.normalizer.norm(float(json_rel['Startup Cost']), 'Startup Cost')
        # total_cost = self.normalizer.norm(float(json_rel['Total Cost']), 'Total Cost')
        startup_cost = None
        total_cost = None
        rows = self.normalizer.norm(float(json_rel['Plan Rows']), 'Plan Rows')
        width = int(json_rel['Plan Width'])

        if json_rel['Node Type'] in SCAN_TYPES:
            input_relations.append(json_rel["Relation Name"])

        startup_time = None
        if 'Actual Startup Time' in json_rel:
            startup_time = float(json_rel['Actual Startup Time'])
        total_time = None
        if 'Actual Total Time' in json_rel:
            total_time = float(json_rel['Actual Total Time'])

        return SampleEntity(node_type, startup_cost, total_cost, rows, width, left,
                            right, startup_time, total_time,
                            input_relations, self.encode_relation_names(input_relations),
                            operator_embedding)

    def encode_relation_names(self, l):
        encode_arr = np.zeros(len(self.input_relations) + 1)

        for name in l:
            if name not in self.input_relations:
                # -1 means UNKNOWN
                encode_arr[-1] += 1
            else:
                encode_arr[list(self.input_relations).index(name)] += 1
        return encode_arr


def op_to_one_hot(op_name):
    arr = np.zeros(len(OP_TYPES))
    if op_name not in OP_TYPES:
        arr[OP_TYPES.index(UNKNOWN_OP_TYPE)] = 1
    else:
        arr[OP_TYPES.index(op_name)] = 1
    return arr
