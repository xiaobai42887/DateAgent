package com.alibaba.cloud.ai.dataagent.workflow.node;

import com.alibaba.cloud.ai.dataagent.dto.ReactThinkOut;
import com.alibaba.cloud.ai.dataagent.prompt.PromptLoader;
import com.alibaba.cloud.ai.graph.GraphResponse;
import com.alibaba.cloud.ai.graph.OverAllState;
import com.alibaba.cloud.ai.graph.action.NodeAction;
import com.alibaba.cloud.ai.graph.streaming.StreamingOutput;
import com.alibaba.cloud.ai.dataagent.service.llm.LlmService;
import com.alibaba.cloud.ai.dataagent.util.FluxUtil;
import com.alibaba.cloud.ai.dataagent.util.JsonUtil;
import com.alibaba.cloud.ai.dataagent.util.StateUtil;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.AllArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.PromptTemplate;
import org.springframework.stereotype.Component;
import reactor.core.publisher.Flux;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.*;

@Slf4j
@Component
@AllArgsConstructor
public class ReactThinkNode implements NodeAction {

    private final LlmService llmService;

    @Override
    public Map<String, Object> apply(OverAllState state) throws Exception {
        String userQuestion = StateUtil.getStringValue(state, REACT_INPUT_KEY);
        int loopCount = state.value(LOOP_COUNT, 1);
        List<String> historyList = StateUtil.getObjectValue(state, HISTORY_LIST, List.class, new ArrayList<>());

        String historyText = buildHistoryText(historyList);

        String template = PromptLoader.loadPrompt("react-think");

        //获取载入好的提示词

        PromptTemplate promptTemplate = new PromptTemplate(template);

        Map<String, Object> params = new HashMap<>();
        params.put("user_question", userQuestion);
        params.put("loop_count", loopCount);
        params.put("max_loop", MAX_LOOP);
        params.put("history", historyText);
        String prompt = promptTemplate.render(params);
//        自动转换其中的资源类型数据，使用处理好的变量填充模板 得到填充好的提示词

        log.debug("ReactThink prompt built, loopCount={}", loopCount);

        Flux<ChatResponse> responseFlux = llmService.callUser(prompt);

//        把 LLM 的回答解析成 ReactThinkOut 对象写入 State
//        1. FluxUtil.createStreamingGeneratorWithMessages(...) — 把 LLM 的原始 token
//        流包装成带标签的流，前端能实时看到"正在思考分析方案..."→ token 逐字输出 → "思考完成！"
        Flux<GraphResponse<StreamingOutput>> generator = FluxUtil.createStreamingGeneratorWithMessages(
                this.getClass(),
                state,
                "正在思考分析方案...",
                "思考完成！",
                llmOutput -> {
                    String jsonStr = llmOutput.trim();
                    log.info("ReactThink LLM output: {}", jsonStr);
                    ObjectMapper mapper = JsonUtil.getObjectMapper();
                    ReactThinkOut thinkOutput = null;
                    try {
                        thinkOutput = mapper.readValue(jsonStr, ReactThinkOut.class);
                    } catch (JsonProcessingException e) {
                        throw new RuntimeException(e);
                    }
                    return Map.of(THINK_NODE_OUTPUT, thinkOutput);
                },
                responseFlux);

        return Map.of(THINK_NODE_OUTPUT, generator);
    }

    private String buildHistoryText(List<String> historyList) {
        if (historyList == null || historyList.isEmpty()) {
            return "(无)";
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < historyList.size(); i++) {
            sb.append("- 第").append(i + 1).append("轮：").append(historyList.get(i)).append("\n");
        }
        return sb.toString();
    }
}
