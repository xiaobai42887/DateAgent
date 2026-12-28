package com.alibaba.cloud.ai.dataagent.workflow.dispatcher;

import com.alibaba.cloud.ai.dataagent.dto.ObserveOutput;
import com.alibaba.cloud.ai.dataagent.util.StateUtil;
import com.alibaba.cloud.ai.graph.OverAllState;
import com.alibaba.cloud.ai.graph.action.EdgeAction;
import lombok.extern.slf4j.Slf4j;

import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.*;
import static com.alibaba.cloud.ai.graph.StateGraph.END;

/**
 * @author xiaobai
 */
@Slf4j
public class ReactObserveDispatcher implements EdgeAction {
    @Override
    public String apply(OverAllState state) throws Exception {
        ObserveOutput observeOutput = StateUtil.getObjectValue(state,OBSERVE_NODE_OUTPUT,ObserveOutput.class);
        int loopcount = state.value(LOOP_COUNT,0);

        boolean finished = observeOutput.isFinished();
        boolean reachLimit = loopcount > MAX_LOOP;

        log.info("ReactObserveDispatcher routing: finished={}, loopCount={}, maxLoop={}", finished, loopcount, MAX_LOOP);

        if (reachLimit || finished) {
            log.info("循环次数达到上限或分析完成");
            return END;
        }
        log.info("信息不足开启下一轮");
        return THINK_NODE;

    }
}
