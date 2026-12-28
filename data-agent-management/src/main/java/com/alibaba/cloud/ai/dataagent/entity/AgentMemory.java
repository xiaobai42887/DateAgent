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

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.time.LocalDateTime;

/**
 * Agent 长期记忆实体，对应 agent_memory 表。一条记录 = 从某次对话中抽取出来的一条可长期复用的记忆。
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class AgentMemory {

	private Long id;

	private Integer agentId;

	private String threadId;

	private String memoryText;

	@Builder.Default
	private String memoryType = "fact";

	@Builder.Default
	private Double importance = 1.0;

	@Builder.Default
	private Integer vectorSyncStatus = 0;

	@Builder.Default
	private Integer vectorSyncRetryCount = 0;

	private LocalDateTime lastAccessedAt;

	private LocalDateTime createTime;

	private LocalDateTime updateTime;

}
