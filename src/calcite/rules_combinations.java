import main.RuleAnalyzer;

public class rules_combinations {
    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("Input query and db");
            System.exit(1);
        }
        
        String query = args[0];
        String db_id = args[1];

        // String query = "select ps_partkey, sum(ps_supplycost * ps_availqty) as total_value from partsupp, supplier, nation where ps_suppkey = s_suppkey and s_nationkey = n_nationkey and n_name = 'GERMANY' group by ps_partkey having sum(ps_supplycost * ps_availqty) > (select sum(ps_supplycost * ps_availqty) * 0.0001000000 from partsupp, supplier, nation where ps_suppkey = s_suppkey and s_nationkey = n_nationkey and n_name = 'GERMANY') order by total_value desc;";
        // String db_id = "tpch";

        RuleAnalyzer ruleAnalyzer = new RuleAnalyzer(query, db_id);
        ruleAnalyzer.analyze();

        // System.out.println("Rule Dependencies: " + ruleAnalyzer.getRuleDependencies());
        // System.out.println("Rule Conflicts: " + ruleAnalyzer.getRuleConflicts());

        ruleAnalyzer.generateLogicalPlans();

        System.out.println("RBO Time: " + String.format("%d", ruleAnalyzer.getRboTime()) + "ms");
    }
}
