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
package com.alibaba.cloud.ai.dataagent.service.memory;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

/**
 * 记忆向量同步补偿任务：定期扫描 MySQL 中待同步的记忆，重试写入向量库。
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class MemoryVectorSyncTask {

	private final MemoryService memoryService;

	@Scheduled(fixedDelay = 60000, initialDelay = 60000)
	public void retryPendingVectorSync() {
		try {
			memoryService.retryPendingVectorSync();
		}
		catch (Exception e) {
			log.warn("Memory vector sync compensation task failed", e);
		}
	}

}
