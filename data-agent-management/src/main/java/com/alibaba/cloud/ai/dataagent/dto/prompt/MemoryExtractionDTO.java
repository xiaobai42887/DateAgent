package com.alibaba.cloud.ai.dataagent.dto.prompt;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.annotation.JsonPropertyDescription;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@NoArgsConstructor
public class MemoryExtractionDTO {
    //一句话概括的，值得跨会话长期记忆的事实/偏好/结论
    @JsonProperty("fact")
    @JsonPropertyDescription("一句话概括的，值得跨会话长期记忆的事实/偏好/结论")
    private String fact;

    //记忆类型
    @JsonProperty("type")
    @JsonPropertyDescription("记忆类型,只能是:fact-客观事实,preference-用户偏好,conclusion-分析结论")
    private String type;

    // 重要度
    @JsonProperty("importance")
    @JsonPropertyDescription("重要度，1-10 的数字，越高代表越重要")
    private Double importance;

}
