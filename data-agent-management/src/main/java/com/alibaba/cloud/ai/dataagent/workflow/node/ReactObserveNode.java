package com.alibaba.cloud.ai.dataagent.workflow.node;

import com.alibaba.cloud.ai.dataagent.dto.ObserveOutput;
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

/**
 * @author xiaobai
 */

/**
 *   职责：观察 ActNode 的执行结果，调用 LLM 判断"信息是否足够回答用户问题"。如果不够，递增轮次、更新历史记录，让
 *   Dispatcher 路由回 ThinkNode。
 */
@Slf4j
@Component
@AllArgsConstructor
public class ReactObserveNode implements NodeAction {

    private final LlmService llmService;

    @Override
    public Map<String, Object> apply(OverAllState state) throws Exception {
        // ===== 1. 从 State 读取所有输入 =====
        String userQuestion = StateUtil.getStringValue(state, REACT_INPUT_KEY);
        int loopCount = state.value(LOOP_COUNT, 1);
        // 读取 ThinkNode 的输出，拿到本轮执行的 action 类型
        ReactThinkOut thinkOutput = StateUtil.getObjectValue(state, THINK_NODE_OUTPUT, ReactThinkOut.class);
        String action = thinkOutput.getAction();

        String actionResult = StateUtil.getStringValue(state, ACT_NODE_OUTPUT);

        List<String> historyList = StateUtil.getObjectValue(state, HISTORY_LIST, List.class, new ArrayList<>());
        String historyText = buildHistoryText(historyList);

        String template = PromptLoader.loadPrompt("react-observe");
        PromptTemplate promptTemplate = new PromptTemplate(template);
        Map<String, Object> params = new HashMap<>();
        params.put("user_question", userQuestion);
        params.put("loop_count", loopCount);
        params.put("max_loop", MAX_LOOP);
        params.put("action", action);
        params.put("action_result", actionResult);
        params.put("history", historyText);
        String prompt = promptTemplate.render(params);

        log.debug("ReactObserve prompt built, loopCount={}, action={}", loopCount, action);

        Flux<ChatResponse> responseFlux = llmService.callUser(prompt);

        Flux<GraphResponse<StreamingOutput>> generator = FluxUtil.createStreamingGeneratorWithMessages(
                this.getClass(),
                state,
                "正在分析执行结果...",
                "分析完成！",
                llmOutput -> {
                    String jsonStr = llmOutput.trim();
                    log.info("ReactObserve LLM output: {}", jsonStr);
                    ObjectMapper mapper = JsonUtil.getObjectMapper();//反序列化
                    ObserveOutput observeOutput = null;
                    try {
                        observeOutput = mapper.readValue(jsonStr, ObserveOutput.class);
                    } catch (JsonProcessingException e) {
                        throw new RuntimeException(e);
                    }

                    Map<String, Object> resultMap = new HashMap<>();
                    resultMap.put(OBSERVE_NODE_OUTPUT, observeOutput);

                    if (!observeOutput.isFinished()) {
                        String record = "第" + loopCount + "轮 (" + action + ")："
                                + observeOutput.getObservation();
                        historyList.add(record);
                        resultMap.put(HISTORY_LIST, historyList);
                        resultMap.put(LOOP_COUNT, loopCount + 1);
                    }

                    return resultMap;
                },
                responseFlux);


        return Map.of(OBSERVE_NODE_OUTPUT, generator);
    }

    private String buildHistoryText(List<String> historyList) {
        if (historyList == null || historyList.isEmpty()) {
            return "(无)";
        }
        StringBuilder sb = new StringBuilder();//循环加字符用StringBuilder
        for (int i = 0; i < historyList.size(); i++) {
            sb.append("- ").append(historyList.get(i)).append("\n");
        }
        return sb.toString();
    }
}
