package com.alibaba.cloud.ai.dataagent.dto;

/**
 * @author xiaobai
 */

import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.annotation.JsonPropertyDescription;
import lombok.Data;
import lombok.NoArgsConstructor;

/**
 * ObserveNode 调用 LLM 后的输出。LLM 观察工具执行结果，判断"信息够不够回答用户问题"。
 */
@Data
@NoArgsConstructor
public class ObserveOutput {
    @JsonProperty("observation")
    @JsonPropertyDescription("对当前轮工具执行结果的观察和总结")
    private String observation;

    @JsonProperty("finished")
    @JsonPropertyDescription("是否已经收集到足够信息回答用户问题")
    private boolean finished;

    @JsonProperty("finalAnswer")
    @JsonPropertyDescription("如果信息足够，给出最终答案；否则为空")
    private String finalAnswer;

}
