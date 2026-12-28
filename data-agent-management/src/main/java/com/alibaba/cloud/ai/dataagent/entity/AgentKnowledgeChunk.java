/*
 * Copyright 2024-2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.alibaba.cloud.ai.dataagent.entity;

import com.fasterxml.jackson.annotation.JsonFormat;
import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.time.LocalDateTime;

/**
 * 知识库父子分块的父块。
 *
 * <p>
 * 子块进向量库负责被检索，父块存本表负责被 LLM 阅读，两者通过 parentChunkId 关联。
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
public class AgentKnowledgeChunk {

	private Long id;

	/** 父块业务ID，格式 {agentKnowledgeId}_{chunkIndex} */
	private String parentChunkId;

	/** 关联的 agent_knowledge.id */
	private Integer agentKnowledgeId;

	/** 关联的智能体ID */
	private Integer agentId;

	/** 父块在该知识内的序号，从0开始 */
	private Integer chunkIndex;

	/** 父块文本，检索命中子块后返回给 LLM 的完整上下文 */
	private String content;

	/** 父块字符数 */
	private Integer charCount;

	@JsonFormat(pattern = "yyyy-MM-dd HH:mm:ss", timezone = "GMT+8")
	private LocalDateTime createdTime;

	@JsonFormat(pattern = "yyyy-MM-dd HH:mm:ss", timezone = "GMT+8")
	private LocalDateTime updatedTime;

}
