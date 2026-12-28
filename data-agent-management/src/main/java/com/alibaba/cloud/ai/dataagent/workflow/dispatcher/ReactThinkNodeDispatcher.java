package com.alibaba.cloud.ai.dataagent.workflow.dispatcher;

import com.alibaba.cloud.ai.dataagent.dto.ReactThinkOut;
import com.alibaba.cloud.ai.dataagent.util.StateUtil;
import com.alibaba.cloud.ai.graph.OverAllState;
import com.alibaba.cloud.ai.graph.action.EdgeAction;
import lombok.extern.slf4j.Slf4j;

import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.ACT_NODE;
import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.THINK_NODE_OUTPUT;
import static com.alibaba.cloud.ai.graph.StateGraph.END;

/**
 * @author xiaobai
 */
@Slf4j
public class ReactThinkNodeDispatcher implements EdgeAction {

    @Override
    public String apply(OverAllState state) throws Exception {
        ReactThinkOut reactThinkOut = StateUtil.getObjectValue(state,THINK_NODE_OUTPUT,ReactThinkOut.class);
        String action = reactThinkOut.getAction();
        log.info("ReactThinkDispatcher routing: action={}", action);

        if ("FINAL_ANSWER".equals(action)) {
            log.info("LLM决定直接回答");
            return END;
        }
        log.info("需要执行工具，跳转到 ActNode");
        return ACT_NODE;
    }
}
