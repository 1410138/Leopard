package main;
import org.apache.calcite.plan.RelOptListener;
import java.util.*;
import java.io.*;

public class RuleTracker implements RelOptListener {
    private final BufferedWriter ruleLogWriter;
    private final Set<String> seenRules = new HashSet<>();
    private boolean isEnabled = true;

    public RuleTracker(String logFileName) throws IOException {
        this.ruleLogWriter = new BufferedWriter(new FileWriter(logFileName));
    }

    @Override
    public void ruleAttempted(RuleAttemptedEvent event) {}

    @Override
    public void ruleProductionSucceeded(RuleProductionEvent event) {
        if (!isEnabled) return;
        try {
            String rule = event.getRuleCall().getRule().toString();
            if (seenRules.add(rule)) {
                ruleLogWriter.write(String.format("%s\n", rule));
                ruleLogWriter.flush();
            }
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
    
    public void setEnabled(boolean enabled) {
        this.isEnabled = enabled;
    }

    @Override
    public void relEquivalenceFound(RelEquivalenceEvent event) {}

    @Override
    public void relDiscarded(RelDiscardedEvent event) {}

    @Override
    public void relChosen(RelChosenEvent event) {}

    public void close() throws IOException {
        ruleLogWriter.close();
    }
}