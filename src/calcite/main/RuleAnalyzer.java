package main;

import org.apache.calcite.plan.volcano.VolcanoPlanner;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.rules.CoreRules;
import org.apache.calcite.rel.rules.PruneEmptyRules;
import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.tools.*;
import org.apache.calcite.sql.parser.SqlParser;
import org.apache.calcite.sql.validate.SqlConformanceEnum;
import org.apache.calcite.util.SourceStringReader;
import org.apache.calcite.rel.RelRoot;
import org.apache.calcite.sql.SqlNode;
import org.apache.calcite.config.Lex;
import org.apache.calcite.plan.Convention;
import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.rel.rel2sql.RelToSqlConverter;
import org.apache.calcite.sql.dialect.PostgresqlSqlDialect;
import com.alibaba.fastjson.JSONArray;

import java.util.stream.Collectors;
import java.util.*;
import java.io.*;

import static org.apache.calcite.avatica.util.Casing.UNCHANGED;
import static org.apache.calcite.avatica.util.Quoting.DOUBLE_QUOTE;

public class RuleAnalyzer {
    private final String query;
    private final String dbId;
    private List<String> baseSequence;
    private String basePlan;
    private Set<String> effectiveRules;
    private Set<String> combinedRules;
    private Map<String, Set<String>> ruleDependencies;  // rule -> rules it depends on
    private Map<String, Set<String>> ruleConflicts;     // rule -> rules it conflicts with
    private SchemaPlus schema;
    private FrameworkConfig config;
    private Planner planner;
    private VolcanoPlanner volcanoPlanner;
    private RelNode relNode;
    private Map<String, RelOptRule> ruleMap;
    private Set<RelOptRule> allRules;
    private String storePath;
    private long rboTime;
    private long totalCombinations;
    private long conflictPrunedCombinations;
    private long dependencyPrunedCombinations;
    
    public RuleAnalyzer(String query, String dbId) throws Exception {
        this.query = query;
        this.dbId = dbId;
        this.baseSequence = new ArrayList<>();
        this.effectiveRules = new HashSet<>();
        this.combinedRules = new HashSet<>();
        this.ruleDependencies = new HashMap<>();
        this.ruleConflicts = new HashMap<>();
        this.ruleMap = new HashMap<>();
        this.allRules = new HashSet<>();
        initializeAllRules();
        initializeRuleMap();
        initializeSchema();
        this.planner = Frameworks.getPlanner(this.config);
        this.relNode = SQL2RelNode();
        initializeVolcanoPlanner();
        this.storePath = "history/rbo/" + dbId + "/" + Utils.md5(query);
        File file = new File(this.storePath);
        if (!file.exists()) {
            file.mkdirs();
        }
        this.rboTime = 0;
        this.totalCombinations = 0;
        this.conflictPrunedCombinations = 0;
        this.dependencyPrunedCombinations = 0;
    }

    private void initializeAllRules() {
        this.allRules.add(CoreRules.AGGREGATE_EXPAND_DISTINCT_AGGREGATES);
        this.allRules.add(CoreRules.AGGREGATE_EXPAND_DISTINCT_AGGREGATES_TO_JOIN);
        // tpch中不应用聚集下推
        if (!this.dbId.equals("tpch")) {
            this.allRules.add(CoreRules.AGGREGATE_JOIN_TRANSPOSE_EXTENDED);
        }
        this.allRules.add(CoreRules.AGGREGATE_PROJECT_MERGE);
        this.allRules.add(CoreRules.AGGREGATE_ANY_PULL_UP_CONSTANTS);
        this.allRules.add(CoreRules.AGGREGATE_UNION_AGGREGATE);
        this.allRules.add(CoreRules.AGGREGATE_UNION_TRANSPOSE);
        this.allRules.add(CoreRules.AGGREGATE_VALUES);
        this.allRules.add(CoreRules.AGGREGATE_REMOVE);
        this.allRules.add(PruneEmptyRules.AGGREGATE_INSTANCE);
    
        this.allRules.add(CoreRules.FILTER_AGGREGATE_TRANSPOSE);
        this.allRules.add(CoreRules.FILTER_CORRELATE);
        this.allRules.add(CoreRules.FILTER_INTO_JOIN);
        this.allRules.add(CoreRules.JOIN_CONDITION_PUSH);
        this.allRules.add(CoreRules.FILTER_MERGE);
        this.allRules.add(CoreRules.FILTER_SCAN);
        this.allRules.add(CoreRules.FILTER_MULTI_JOIN_MERGE);
        this.allRules.add(CoreRules.FILTER_PROJECT_TRANSPOSE);
        this.allRules.add(CoreRules.FILTER_SET_OP_TRANSPOSE);
        this.allRules.add(CoreRules.FILTER_TABLE_FUNCTION_TRANSPOSE);
        this.allRules.add(CoreRules.FILTER_REDUCE_EXPRESSIONS);
        this.allRules.add(PruneEmptyRules.FILTER_INSTANCE);
    
        this.allRules.add(CoreRules.JOIN_EXTRACT_FILTER);
        this.allRules.add(CoreRules.JOIN_PROJECT_BOTH_TRANSPOSE);
        this.allRules.add(CoreRules.JOIN_PROJECT_LEFT_TRANSPOSE);
        this.allRules.add(CoreRules.JOIN_PROJECT_RIGHT_TRANSPOSE);
        this.allRules.add(CoreRules.JOIN_LEFT_UNION_TRANSPOSE);
        this.allRules.add(CoreRules.JOIN_RIGHT_UNION_TRANSPOSE);
        this.allRules.add(CoreRules.SEMI_JOIN_REMOVE);
        this.allRules.add(CoreRules.JOIN_REDUCE_EXPRESSIONS);
        this.allRules.add(PruneEmptyRules.JOIN_LEFT_INSTANCE);
        this.allRules.add(PruneEmptyRules.JOIN_RIGHT_INSTANCE);
        this.allRules.add(CoreRules.JOIN_PUSH_EXPRESSIONS);
    
        this.allRules.add(CoreRules.PROJECT_CORRELATE_TRANSPOSE);
        this.allRules.add(CoreRules.PROJECT_MERGE);
        this.allRules.add(CoreRules.PROJECT_MULTI_JOIN_MERGE);
        this.allRules.add(CoreRules.PROJECT_REMOVE);
        this.allRules.add(CoreRules.PROJECT_SUB_QUERY_TO_CORRELATE);
        this.allRules.add(CoreRules.PROJECT_REDUCE_EXPRESSIONS);
        this.allRules.add(PruneEmptyRules.PROJECT_INSTANCE);
        this.allRules.add(CoreRules.PROJECT_FILTER_TRANSPOSE);
    
        this.allRules.add(CoreRules.SORT_JOIN_TRANSPOSE);
        this.allRules.add(CoreRules.SORT_PROJECT_TRANSPOSE);
        this.allRules.add(CoreRules.SORT_UNION_TRANSPOSE);
        this.allRules.add(CoreRules.SORT_REMOVE_CONSTANT_KEYS);
        this.allRules.add(CoreRules.SORT_REMOVE);
        this.allRules.add(PruneEmptyRules.SORT_INSTANCE);
        this.allRules.add(PruneEmptyRules.SORT_FETCH_ZERO_INSTANCE);
    
        this.allRules.add(CoreRules.UNION_MERGE);
        this.allRules.add(CoreRules.UNION_REMOVE);
        this.allRules.add(CoreRules.UNION_TO_DISTINCT);
        this.allRules.add(CoreRules.UNION_PULL_UP_CONSTANTS);
        this.allRules.add(PruneEmptyRules.UNION_INSTANCE);
        this.allRules.add(PruneEmptyRules.INTERSECT_INSTANCE);
        this.allRules.add(PruneEmptyRules.MINUS_INSTANCE);
    }
    private void initializeRuleMap() {
        for (RelOptRule rule : this.allRules) {
            this.ruleMap.put(rule.toString(), rule);
        }
    }

    private void initializeSchema() throws Exception {
        // 读取schema
        File file = new File("data/schemas/" + dbId + ".json");
        JSONArray schemaJson = Utils.readJsonFile(file.getAbsolutePath());
        this.schema = Utils.createSchema(schemaJson);
        
        // 配置 parser
        SqlParser.Config parserConfig = SqlParser.config()
            .withLex(Lex.MYSQL)
            .withUnquotedCasing(UNCHANGED)
            .withCaseSensitive(false)
            .withQuoting(DOUBLE_QUOTE)
            .withConformance(SqlConformanceEnum.MYSQL_5);
            
        this.config = Frameworks.newConfigBuilder()
            .parserConfig(parserConfig)
            .defaultSchema(schema)
            .build();
    }

    private void initializeVolcanoPlanner() throws Exception {
        this.volcanoPlanner = (VolcanoPlanner) this.relNode.getCluster().getPlanner();
        this.volcanoPlanner.setNoneConventionHasInfiniteCost(false);
    }

    private RelNode SQL2RelNode() throws Exception {
        String sql = this.query;
        sql = sql.replace(";", "");
        sql = sql.replace("!=", "<>");
        SqlNode sqlNode = this.planner.parse(new SourceStringReader(sql));
        sqlNode = this.planner.validate(sqlNode);
        RelRoot relRoot = this.planner.rel(sqlNode);
        return relRoot.project();
    }

    private void addAllRules() {
        for (RelOptRule rule : this.allRules) {
            this.volcanoPlanner.addRule(rule);
        }
    }

    private String getRewriteSQL() throws Exception {
        RelNode logicalPlan = this.volcanoPlanner.changeTraits(this.relNode, 
            this.relNode.getTraitSet().replace(Convention.NONE));
        this.volcanoPlanner.setRoot(logicalPlan);
        RelNode optimizedLogicalPlan = this.volcanoPlanner.findBestExp();

        RelToSqlConverter converter = new RelToSqlConverter(PostgresqlSqlDialect.DEFAULT);
        String rewriteSql = converter.visitRoot(optimizedLogicalPlan)
            .asStatement().toSqlString(PostgresqlSqlDialect.DEFAULT).getSql();

        // 将sql中的MIN(TRUE)替换为TRUE
        rewriteSql = rewriteSql.replaceAll("(?i)MIN\\(TRUE\\)", "TRUE");

        // 将sql中的DAY(3)替换为DAY 
        rewriteSql = rewriteSql.replaceAll("(?i)DAY\\(3\\)", "DAY");

        return rewriteSql;
    }

    public void analyze() throws Exception {
        analyzeBaseline();

        long startTime = System.currentTimeMillis();
        analyzeRuleRelations();
        long endTime = System.currentTimeMillis();
        this.rboTime += endTime - startTime;
    }

    private void analyzeBaseline() throws Exception {
        RuleTracker tracker = new RuleTracker(this.storePath + "/base_sequence.csv");
        this.volcanoPlanner.addListener(tracker);
        
        this.volcanoPlanner.clear();
        addAllRules();
        
        this.basePlan = getRewriteSQL();
        File basePlanFile = new File(this.storePath + "/base_rewrite_sql");
        if (!basePlanFile.exists()) {
            basePlanFile.createNewFile();
        }
        try (PrintWriter writer = new PrintWriter(new FileWriter(basePlanFile))) {
            writer.println(this.basePlan);
        }
        
        List<String> sequence = Utils.readSequenceFromFile(this.storePath + "/base_sequence.csv");
        this.baseSequence = new ArrayList<>(new LinkedHashSet<>(sequence));
        System.out.println("Base sequence: " + this.baseSequence);
        tracker.setEnabled(false);

        Set<String> uselessRules = pruneUselessRules(sequence);
        System.out.println("Useless rules: " + uselessRules);
        
        this.baseSequence.removeAll(uselessRules);
        this.effectiveRules = new HashSet<>(this.baseSequence);
        this.combinedRules = new HashSet<>(this.baseSequence);
        this.allRules.removeAll(uselessRules.stream()
            .map(name -> this.ruleMap.get(name))
            .collect(Collectors.toSet()));
        System.out.println("pruned base sequence: " + this.baseSequence);
        tracker.close();
    }

    private Set<String> pruneUselessRules(List<String> sequence) throws Exception {
        Set<String> uselessRules = new HashSet<>();
        for (String rule : sequence) {
            this.volcanoPlanner.clear();
            addAllRules();

            RelOptRule disabledRule = this.ruleMap.get(rule);
            this.volcanoPlanner.removeRule(disabledRule);

            String sql = getRewriteSQL();
            if (sql.equals(this.basePlan)) {
                uselessRules.add(rule);
            }
        }
        return uselessRules;
    }

    private void analyzeRuleRelations() throws Exception {
        // 分析冲突关系
        for (String rule : this.effectiveRules) {
            System.out.println("Analyzing rule conflicts: " + rule);
            this.volcanoPlanner.clear();
            addAllRules();
            this.volcanoPlanner.removeRule(this.ruleMap.get(rule));
            
            RuleTracker tracker = new RuleTracker(this.storePath + "/" + rule + "_conflict_analyze_sequence.csv");
            this.volcanoPlanner.addListener(tracker);
            getRewriteSQL();
            List<String> newSequence = Utils.readSequenceFromFile(this.storePath + "/" + rule + "_conflict_analyze_sequence.csv");
            newSequence = new ArrayList<>(new LinkedHashSet<>(newSequence));
            tracker.setEnabled(false);
            System.out.println("newSequence: " + newSequence);

            Set<String> newRules = new HashSet<>(newSequence);
            newRules.removeAll(this.baseSequence);
            this.combinedRules.addAll(newRules);
            if (!newRules.isEmpty()) {
                this.ruleConflicts.put(rule, newRules);
                System.out.println("Rule " + rule + " conflicts with: " + newRules);
                for (String newRule : newRules) {
                    Set<String> conflicts = this.ruleConflicts.computeIfAbsent(
                        newRule, k -> new HashSet<>());
                    conflicts.add(rule);
                    System.out.println("Rule " + newRule + " conflicts with: " + rule);
                }
            }
        }
        // 分析依赖关系
        for (String rule : this.effectiveRules) {
            System.out.println("Analyzing rule dependencies: " + rule);
            this.volcanoPlanner.clear();
            addAllRules();
            this.volcanoPlanner.removeRule(this.ruleMap.get(rule));
            Set<String> conflicts = this.ruleConflicts.get(rule);
            if (conflicts != null) {
                for (String conflictRule : conflicts) {
                    this.volcanoPlanner.removeRule(this.ruleMap.get(conflictRule));
                }
            }
            
            RuleTracker tracker = new RuleTracker(this.storePath + "/" + rule + "_dependency_analyze_sequence.csv");
            this.volcanoPlanner.addListener(tracker);
            getRewriteSQL();

            List<String> newSequence = Utils.readSequenceFromFile(this.storePath + "/" + rule + "_dependency_analyze_sequence.csv");
            newSequence = new ArrayList<>(new LinkedHashSet<>(newSequence));
            tracker.setEnabled(false);
            System.out.println("newSequence: " + newSequence);

            Set<String> missingRules = new HashSet<>(this.effectiveRules);
            missingRules.removeAll(newSequence);
            missingRules.remove(rule);

            if (!missingRules.isEmpty()) {
                int index = this.baseSequence.indexOf(rule);
                for (String missingRule : missingRules) {
                    if (this.baseSequence.indexOf(missingRule) > index) {
                        Set<String> dependencies = this.ruleDependencies.computeIfAbsent(
                            missingRule, k -> new HashSet<>());
                        dependencies.add(rule);
                        System.out.println("Rule " + missingRule + " depends on: " + rule);
                    }
                }
            }
        }
    }

    public Map<String, Set<String>> getRuleDependencies() {
        return this.ruleDependencies;
    }

    public Map<String, Set<String>> getRuleConflicts() {
        return this.ruleConflicts;
    }

    public Set<String> getCombinedRules() {
        return this.combinedRules;
    }

    public long getRboTime() {
        return this.rboTime;
    }

    public List<Set<String>> generateValidRuleCombinations() {
        List<Set<String>> validCombinations = new ArrayList<>();
        List<String> rulesList = new ArrayList<>(this.combinedRules);
        
        // 重置统计信息
        this.totalCombinations = 0;
        this.conflictPrunedCombinations = 0;
        this.dependencyPrunedCombinations = 0;
        
        // 空集合
        validCombinations.add(new HashSet<>());
        this.totalCombinations = 1;
        
        // 从1到n个规则的所有组合
        for (int len = 1; len <= rulesList.size(); len++) {
            generateCombinations(rulesList, len, 0, new HashSet<>(), validCombinations);
        }
        
        // 打印统计信息
        System.out.println("规则组合统计信息:");
        System.out.println("总组合数: " + this.totalCombinations);
        System.out.println("因冲突关系剪掉的组合数: " + this.conflictPrunedCombinations);
        System.out.println("因依赖关系剪掉的组合数: " + this.dependencyPrunedCombinations);
        System.out.println("有效组合数: " + validCombinations.size());
        
        return validCombinations;
    }
    
    private void generateCombinations(List<String> rules, int len, int start, 
            Set<String> current, List<Set<String>> result) {
        if (current.size() == len) {
            this.totalCombinations++;
            if (isValidCombination(current)) {
                result.add(new HashSet<>(current));
            }
            return;
        }
        
        for (int i = start; i < rules.size(); i++) {
            String rule = rules.get(i);
            current.add(rule);
            generateCombinations(rules, len, i + 1, current, result);
            current.remove(rule);
        }
    }
    
    private boolean isValidCombination(Set<String> combination) {
        // 检查冲突关系
        for (String rule : combination) {
            Set<String> conflicts = ruleConflicts.get(rule);
            if (conflicts != null) {
                for (String conflict : conflicts) {
                    if (combination.contains(conflict)) {
                        this.conflictPrunedCombinations++;
                        return false;
                    }
                }
            }
        }
        
        // 检查依赖关系
        for (String rule : combination) {
            Set<String> dependencies = ruleDependencies.get(rule);
            if (dependencies != null && !combination.containsAll(dependencies)) {
                this.dependencyPrunedCombinations++;
                return false;
            }
        }
        
        return true;
    }

    public Map<String, Set<String>> generateLogicalPlans() throws Exception {
        long startTime = System.currentTimeMillis();
        List<Set<String>> combinations = generateValidRuleCombinations();
        Map<String, Set<String>> sqlToRule = new HashMap<>();
        Map<Set<String>, String> ruleToSql = new HashMap<>();
        
        for (Set<String> combination : combinations) {
            // 清除现有规则并添加当前组合中的规则
            this.volcanoPlanner.clear();
            for (String rule : combination) {
                this.volcanoPlanner.addRule(this.ruleMap.get(rule));
            }
            
            // 获取重写后的SQL
            String rewrittenSQL = getRewriteSQL();
            
            // 存储SQL和规则组合的映射关系
            sqlToRule.computeIfAbsent(rewrittenSQL, k -> combination);
            ruleToSql.put(combination, rewrittenSQL);
        }

        long endTime = System.currentTimeMillis();
        this.rboTime += endTime - startTime;
        
        if (this.dbId.equals("tpch")) {
            // 判断输入的sql是否含有子查询
            if (this.query.toLowerCase().matches(".*\\(\\s*select.*")) {
                String sql = this.query;
                sql = sql.replaceAll("(?i)MIN\\(TRUE\\)", "TRUE");
                sql = sql.replaceAll("(?i)DAY\\(3\\)", "DAY");
                sqlToRule.put(sql, new HashSet<>());
            }
        }

        // 将结果保存到文件
        String resultPath = this.storePath + "/logical_plans.txt";
        try (PrintWriter writer = new PrintWriter(new FileWriter(resultPath))) {
            sqlToRule.forEach((sql, rules) -> {
                writer.println("SQL: " + sql);
                writer.println("Rules: " + rules);
                writer.println("-------------------");
            });
        }    
        
        return sqlToRule;
    }
}