package com.alibaba.cloud.ai.dataagent.config;

/**
 * @author xiaobai
 */

import com.alibaba.cloud.ai.dataagent.util.NodeBeanUtil;
import com.alibaba.cloud.ai.dataagent.workflow.dispatcher.ReactObserveDispatcher;
import com.alibaba.cloud.ai.dataagent.workflow.dispatcher.ReactThinkNodeDispatcher;
import com.alibaba.cloud.ai.dataagent.workflow.node.ReactActNode;
import com.alibaba.cloud.ai.dataagent.workflow.node.ReactObserveNode;
import com.alibaba.cloud.ai.dataagent.workflow.node.ReactThinkNode;
import com.alibaba.cloud.ai.graph.KeyStrategy;
import com.alibaba.cloud.ai.graph.KeyStrategyFactory;
import com.alibaba.cloud.ai.graph.StateGraph;
import com.alibaba.cloud.ai.graph.exception.GraphStateException;
import lombok.extern.slf4j.Slf4j;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import java.util.HashMap;
import java.util.Map;

import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.*;
import static com.alibaba.cloud.ai.graph.StateGraph.END;
import static com.alibaba.cloud.ai.graph.StateGraph.START;
import static com.alibaba.cloud.ai.graph.action.AsyncEdgeAction.edge_async;

/**
 * 把 3 个 Node + 2 个 Dispatcher 组装成一个 StateGraph，注册为 Spring Bean。
 */
@Configuration
@Slf4j
public class ReactLoopConfig {
    @Bean
    public StateGraph reactStateGraph(NodeBeanUtil nodeBeanUtil) throws GraphStateException {
        //框架需要把值以覆盖的方式合并回OverAllState
        KeyStrategyFactory keyStrategyFactory = () -> {
            HashMap<String, KeyStrategy> map = new HashMap<>();
            map.put(THINK_NODE_OUTPUT, KeyStrategy.REPLACE);
            map.put(ACT_NODE_OUTPUT, KeyStrategy.REPLACE);
            map.put(OBSERVE_NODE_OUTPUT, KeyStrategy.REPLACE);
            map.put(LOOP_COUNT, KeyStrategy.REPLACE);
            map.put(HISTORY_LIST, KeyStrategy.REPLACE);
            map.put(REACT_INPUT_KEY, KeyStrategy.REPLACE);
            map.put(REACT_RESULT, KeyStrategy.REPLACE);
            return map;
        };

        //2 . 创建图并添加节点
        StateGraph stateGraph = new StateGraph(REACT_LOOP_GRAPH, keyStrategyFactory)
//        把它包装成异步版本，让框架能在反应式线程池里调度执行，
                .addNode(THINK_NODE, nodeBeanUtil.getNodeBeanAsync(ReactThinkNode.class))
                .addNode(ACT_NODE, nodeBeanUtil.getNodeBeanAsync(ReactActNode.class))
                .addNode(OBSERVE_NODE, nodeBeanUtil.getNodeBeanAsync(ReactObserveNode.class))

                //3.定义节点之间怎么转换
                .addEdge(START, THINK_NODE)
                //参数值，起点，谁来决定，路由表展示可能会走到的节点
                .addConditionalEdges(THINK_NODE, edge_async(new ReactThinkNodeDispatcher()),
                        Map.of(ACT_NODE, ACT_NODE, END, END))

                .addEdge(ACT_NODE, OBSERVE_NODE)
                .addConditionalEdges(OBSERVE_NODE, edge_async(new ReactObserveDispatcher()),
                        Map.of(THINK_NODE, THINK_NODE, END, END));

        log.info("边设置完成执行成功");
        return stateGraph;


    }
}
