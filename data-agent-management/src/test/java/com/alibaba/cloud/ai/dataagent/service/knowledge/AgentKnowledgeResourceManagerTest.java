/*
 * Copyright 2026 the original author or authors.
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
package com.alibaba.cloud.ai.dataagent.service.knowledge;

import com.alibaba.cloud.ai.dataagent.entity.AgentKnowledge;
import com.alibaba.cloud.ai.dataagent.enums.KnowledgeType;
import com.alibaba.cloud.ai.dataagent.mapper.AgentKnowledgeChunkMapper;
import com.alibaba.cloud.ai.dataagent.service.file.FileStorageService;
import com.alibaba.cloud.ai.dataagent.service.vectorstore.AgentVectorStoreService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class AgentKnowledgeResourceManagerTest {

	private AgentKnowledgeResourceManager manager;

	@Mock
	private TextSplitterFactory textSplitterFactory;

	@Mock
	private FileStorageService fileStorageService;

	@Mock
	private AgentVectorStoreService agentVectorStoreService;

	@Mock
	private ParentChildChunkingService parentChildChunkingService;

	@Mock
	private AgentKnowledgeChunkMapper agentKnowledgeChunkMapper;

	@BeforeEach
	void setUp() {
		manager = new AgentKnowledgeResourceManager(textSplitterFactory, fileStorageService, agentVectorStoreService,
				parentChildChunkingService, agentKnowledgeChunkMapper);
	}

	@Test
	void testDeleteFromVectorStore_success() {
		boolean result = manager.deleteFromVectorStore(1, 10);
		assertTrue(result);
		verify(agentVectorStoreService).deleteDocumentsByMetedata(eq("1"), anyMap());
	}

	@Test
	void testDeleteFromVectorStore_notFoundError() {
		doThrow(new RuntimeException("not found")).when(agentVectorStoreService)
			.deleteDocumentsByMetedata(anyString(), anyMap());

		boolean result = manager.deleteFromVectorStore(1, 10);
		assertTrue(result);
	}

	@Test
	void testDeleteFromVectorStore_otherError() {
		doThrow(new RuntimeException("connection refused")).when(agentVectorStoreService)
			.deleteDocumentsByMetedata(anyString(), anyMap());

		boolean result = manager.deleteFromVectorStore(1, 10);
		assertFalse(result);
	}

	@Test
	void testDeleteKnowledgeFile_notDocumentType() {
		AgentKnowledge knowledge = new AgentKnowledge();
		knowledge.setId(10);
		knowledge.setType(KnowledgeType.QA);

		boolean result = manager.deleteKnowledgeFile(knowledge);
		assertTrue(result);
		verify(fileStorageService, never()).deleteFile(anyString());
	}

	@Test
	void testDeleteKnowledgeFile_noFilePath() {
		AgentKnowledge knowledge = new AgentKnowledge();
		knowledge.setId(10);
		knowledge.setType(KnowledgeType.DOCUMENT);
		knowledge.setFilePath(null);

		boolean result = manager.deleteKnowledgeFile(knowledge);
		assertTrue(result);
	}

	@Test
	void testDeleteKnowledgeFile_success() {
		AgentKnowledge knowledge = new AgentKnowledge();
		knowledge.setId(10);
		knowledge.setType(KnowledgeType.DOCUMENT);
		knowledge.setFilePath("uploads/test.pdf");
		when(fileStorageService.deleteFile("uploads/test.pdf")).thenReturn(true);

		boolean result = manager.deleteKnowledgeFile(knowledge);
		assertTrue(result);
	}

	@Test
	void testDeleteKnowledgeFile_deleteFailed() {
		AgentKnowledge knowledge = new AgentKnowledge();
		knowledge.setId(10);
		knowledge.setType(KnowledgeType.DOCUMENT);
		knowledge.setFilePath("uploads/test.pdf");
		when(fileStorageService.deleteFile("uploads/test.pdf")).thenReturn(false);

		boolean result = manager.deleteKnowledgeFile(knowledge);
		assertFalse(result);
	}

	@Test
	void testDeleteKnowledgeFile_fileNotFoundError() {
		AgentKnowledge knowledge = new AgentKnowledge();
		knowledge.setId(10);
		knowledge.setType(KnowledgeType.DOCUMENT);
		knowledge.setFilePath("uploads/test.pdf");
		when(fileStorageService.deleteFile("uploads/test.pdf")).thenThrow(new RuntimeException("No such file"));

		boolean result = manager.deleteKnowledgeFile(knowledge);
		assertTrue(result);
	}

	@Test
	void testDeleteKnowledgeFile_otherError() {
		AgentKnowledge knowledge = new AgentKnowledge();
		knowledge.setId(10);
		knowledge.setType(KnowledgeType.DOCUMENT);
		knowledge.setFilePath("uploads/test.pdf");
		when(fileStorageService.deleteFile("uploads/test.pdf")).thenThrow(new RuntimeException("disk error"));

		boolean result = manager.deleteKnowledgeFile(knowledge);
		assertFalse(result);
	}

	// ------------------------------------------------------------ 资源统一删除

	@Test
	void testDeleteKnowledgeResources_bothSucceed_returnsTrue() {
		when(agentKnowledgeChunkMapper.deleteByAgentKnowledgeId(10)).thenReturn(3);

		boolean result = manager.deleteKnowledgeResources(1, 10);

		assertTrue(result);
		verify(agentKnowledgeChunkMapper).deleteByAgentKnowledgeId(10);
	}

	@Test
	void testDeleteKnowledgeResources_noParentChunks_stillSucceeds() {
		// 非 parent_child 策略的知识本来就没有父块，影响 0 行属于幂等情况，不是失败
		when(agentKnowledgeChunkMapper.deleteByAgentKnowledgeId(10)).thenReturn(0);

		assertTrue(manager.deleteKnowledgeResources(1, 10));
	}

	@Test
	void testDeleteKnowledgeResources_parentDeleteFails_returnsFalse() {
		// 这是第 10 步存在的全部理由：父块删除的真失败不能被吞成成功。
		// 一旦返回 true，调用方就会把 is_resource_cleaned 置 1，父块永久残留且不再重试。
		when(agentKnowledgeChunkMapper.deleteByAgentKnowledgeId(10))
			.thenThrow(new RuntimeException("Table 'agent_knowledge_chunk' doesn't exist"));

		assertFalse(manager.deleteKnowledgeResources(1, 10));
	}

	@Test
	void testDeleteKnowledgeResources_vectorDeleteFails_parentDeleteStillRuns() {
		// 防短路：写成 return a() && b() 的话，向量删除一失败，父块删除整段被跳过，
		// 而"向量删成功、父块没删"恰恰是最容易出现的场景
		doThrow(new RuntimeException("connection refused")).when(agentVectorStoreService)
			.deleteDocumentsByMetedata(anyString(), anyMap());

		boolean result = manager.deleteKnowledgeResources(1, 10);

		assertFalse(result);
		verify(agentKnowledgeChunkMapper).deleteByAgentKnowledgeId(10);
	}

}
