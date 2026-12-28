package com.alibaba.cloud.ai.dataagent.dto;

/**
 * @author xiaobai
 */

import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.annotation.JsonPropertyDescription;
import lombok.Data;
import lombok.NoArgsConstructor;

/**
 * ：ThinkNode 调用 LLM 后，LLM 返回的 JSON 被解析成这个对象。它描述了 LLM"思考后决定做什么"
 */
@Data
@NoArgsConstructor
public class ReactThinkOut {
    @JsonProperty("thought")
    @JsonPropertyDescription("当前轮的思考推理过程")
    private String thought;

//    action 字段的值就是 Dispatcher 路由的判断依据（ThinkDispatcher 读它来决定走哪个分支）
    @JsonProperty("action")
    @JsonPropertyDescription("选择的操作：SQL_QUERY / RAG_SEARCH / FINAL_ANSWER")
    private String action;

    @JsonProperty("actionInput")
    @JsonPropertyDescription("操作的具体输入内容")
    private String actionInput;
}
