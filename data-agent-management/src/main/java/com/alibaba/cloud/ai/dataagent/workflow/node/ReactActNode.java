package com.alibaba.cloud.ai.dataagent.workflow.node;

import com.alibaba.cloud.ai.dataagent.bo.DbConfigBO;
import com.alibaba.cloud.ai.dataagent.bo.schema.ResultSetBO;
import com.alibaba.cloud.ai.dataagent.connector.DbQueryParameter;
import com.alibaba.cloud.ai.dataagent.connector.accessor.Accessor;
import com.alibaba.cloud.ai.dataagent.dto.ReactThinkOut;
import com.alibaba.cloud.ai.dataagent.service.vectorstore.AgentVectorStoreService;
import com.alibaba.cloud.ai.dataagent.util.*;
import com.alibaba.cloud.ai.graph.GraphResponse;
import com.alibaba.cloud.ai.graph.OverAllState;
import com.alibaba.cloud.ai.graph.action.NodeAction;
import com.alibaba.cloud.ai.graph.streaming.StreamingOutput;
import lombok.AllArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.stereotype.Component;
import reactor.core.publisher.Flux;

import java.util.Map;

import static com.alibaba.cloud.ai.dataagent.constant.Constant.AGENT_ID;
import static com.alibaba.cloud.ai.dataagent.constant.DocumentMetadataConstant.BUSINESS_TERM;
import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.ACT_NODE_OUTPUT;
import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.THINK_NODE_OUTPUT;

@Slf4j
@AllArgsConstructor
@Component
public class ReactActNode implements NodeAction {
    private final DatabaseUtil databaseUtil;
    private final AgentVectorStoreService agentVectorStoreService;

    @Override
    public Map<String, Object> apply(OverAllState state) throws Exception {
//        1.读取ThinkNode的输出
        ReactThinkOut reactThinkOut = StateUtil.getObjectValue(state,THINK_NODE_OUTPUT, ReactThinkOut.class);
        String action = reactThinkOut.getAction();
        String actionInput = reactThinkOut.getActionInput();

        log.info("ReactAct executing action={}, input={}", action, actionInput);

        // 2. 根据 action 类型分发执行
        // 封装一下
        String result = executeAction(state, action, actionInput);

        // 3. 把执行结果包装成流式输出
        Flux<ChatResponse> resultFlux = Flux.just(
                ChatResponseUtil.createResponse(result)
        );
        Flux<GraphResponse<StreamingOutput>> generator = FluxUtil.createStreamingGeneratorWithMessages(
                this.getClass(),
                state,
                "正在执行" + action + "...",
                "执行完成！",
                llmOutput -> Map.of(ACT_NODE_OUTPUT, llmOutput.trim()),
                resultFlux);

        return Map.of(ACT_NODE_OUTPUT, generator);
    }


    private String executeAction(OverAllState state, String action, String actionInput) {
        return getString(state, action, actionInput);


    }

    private String getString(OverAllState state, String action, String actionInput) {
        try {
            switch (action) {
                case "SQL_QUERY" ->{
                    return executeSql(state, actionInput);
                }
                case "RAG_SEARCH" ->{
                    return executeRagSearch(state, actionInput);
                }
                case  "FINAL_ANSWER" ->{
                    return actionInput;
                }
                default ->{
                    return "未知操作类型" + action;
                }
            }
        } catch (Exception e) {
            log.error("Action execution failed: {}", e.getMessage(), e);
            return "执行失败:" + e.getMessage();
        }
    }

    private String executeRagSearch(OverAllState state, String actionInput) {
        String agentId = StateUtil.getStringValue(state, AGENT_ID);
        // ② getDocumentsForAgent(agentId, 搜索词, 向量类型)
        //    agentId      — 只在这个 Agent 的知识库范围内搜
        //    actionInput  — 就是 ThinkNode 决定的搜索关键词
        //    BUSINESS_TERM — 只检索"业务术语"类型的文档（不是表结构、不是FAQ）
        var documents = agentVectorStoreService.getDocumentsForAgent(agentId, actionInput,
                BUSINESS_TERM);
        if (documents.isEmpty()) {
            return "未检索到相关知识内容。";
        }

        // ④ 搜到了，拼接成文本格式返回
        StringBuilder sb = new StringBuilder();
        for (var doc : documents) {
            sb.append("【来源：").append(doc.getMetadata().getOrDefault("source", "未知")).append("】\n");
            sb.append(doc.getText()).append("\n");
        }
        return sb.toString();
    }


//    拿到 LLM 生成的 SQL，在实际数据库上执行，把结果序列化为 JSON 字符串返回。
    private String executeSql(OverAllState state, String sql) throws Exception {
        Long agentId = Long.valueOf(StateUtil.getStringValue(state, AGENT_ID));
        Accessor accessor = databaseUtil.getAgentAccessor(agentId);
        DbConfigBO dbConfig = databaseUtil.getAgentDbConfig(agentId);
        DbQueryParameter param = new DbQueryParameter();
        param.setSql(sql);
        ResultSetBO resultSet = accessor.executeSqlAndReturnObject(dbConfig, param);
        return JsonUtil.getObjectMapper().writeValueAsString(resultSet);

    }
}

