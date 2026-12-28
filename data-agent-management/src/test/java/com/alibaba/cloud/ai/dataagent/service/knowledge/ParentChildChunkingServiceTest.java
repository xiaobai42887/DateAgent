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

import com.alibaba.cloud.ai.dataagent.constant.DocumentMetadataConstant;
import com.alibaba.cloud.ai.dataagent.entity.AgentKnowledge;
import com.alibaba.cloud.ai.dataagent.entity.AgentKnowledgeChunk;
import com.alibaba.cloud.ai.dataagent.enums.KnowledgeType;
import com.alibaba.cloud.ai.dataagent.enums.SplitterType;
import com.alibaba.cloud.ai.dataagent.mapper.AgentKnowledgeChunkMapper;
import com.alibaba.cloud.ai.dataagent.properties.DataAgentProperties;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.ai.document.Document;

import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class ParentChildChunkingServiceTest {

	private static final int PARENT_CHUNK_SIZE = 1000;

	private static final int CHILD_CHUNK_SIZE = 200;

	private static final int KNOWLEDGE_ID = 7;

	private static final int AGENT_ID = 3;

	@Mock
	private AgentKnowledgeChunkMapper agentKnowledgeChunkMapper;

	private DataAgentProperties properties;

	private ParentChildChunkingService service;

	@BeforeEach
	void setUp() {
		properties = new DataAgentProperties();
		properties.getParentChild().setParentChunkSize(PARENT_CHUNK_SIZE);
		properties.getParentChild().setChildChunkSize(CHILD_CHUNK_SIZE);
		properties.getParentChild().setParentOverlapChars(0);
		properties.getParentChild().setChildSentenceOverlap(1);
		service = new ParentChildChunkingService(agentKnowledgeChunkMapper, properties);
	}

	@Test
	void ingest_parentOverlapZero_concatenatedParentsReproduceOriginalText() {
		String original = longText(400);

		service.ingest(agentKnowledge(), List.of(new Document(original)));

		List<AgentKnowledgeChunk> parents = insertedParents();
		assertTrue(parents.size() > 1, "文本远长于 parentChunkSize，应当切出多个父块");

		String rejoined = parents.stream().map(AgentKnowledgeChunk::getContent).collect(Collectors.joining());
		assertEquals(original, rejoined, "parentOverlapChars=0 时父块之间不应有任何重复或丢失的文本");
	}

	@Test
	void ingest_parentsAreNotLargerThanParentChunkSize() {
		service.ingest(agentKnowledge(), List.of(new Document(longText(400))));

		for (AgentKnowledgeChunk parent : insertedParents()) {
			assertTrue(parent.getContent().length() <= PARENT_CHUNK_SIZE,
					"父块超过 parentChunkSize: " + parent.getContent().length());
		}
	}

	@Test
	void ingest_childrenAreNotLargerThanChildChunkSize() {
		List<Document> children = service.ingest(agentKnowledge(), List.of(new Document(longText(400))));

		assertFalse(children.isEmpty());
		for (Document child : children) {
			assertTrue(child.getText().length() <= CHILD_CHUNK_SIZE,
					"子块超过 childChunkSize: " + child.getText().length());
		}
	}

	@Test
	void ingest_everyChildPointsToAnInsertedParent() {
		List<Document> children = service.ingest(agentKnowledge(), List.of(new Document(longText(400))));

		Set<String> parentIds = insertedParents().stream()
			.map(AgentKnowledgeChunk::getParentChunkId)
			.collect(Collectors.toSet());

		for (Document child : children) {
			Object parentChunkId = child.getMetadata().get(DocumentMetadataConstant.PARENT_CHUNK_ID);
			assertNotNull(parentChunkId, "子块丢了 parentChunkId，检索时就换不回父块了");
			assertTrue(parentIds.contains(parentChunkId.toString()), "子块指向了一个不存在的父块: " + parentChunkId);
		}
	}

	@Test
	void ingest_neverReturnsParentTextAsAChild() {
		List<Document> children = service.ingest(agentKnowledge(), List.of(new Document(longText(400))));

		Set<String> parentTexts = insertedParents().stream()
			.map(AgentKnowledgeChunk::getContent)
			.collect(Collectors.toSet());

		for (Document child : children) {
			assertFalse(parentTexts.contains(child.getText()), "父块被当成子块返回了，会被 embed 进向量库");
		}
	}

	@Test
	void ingest_parentMetadataIsPopulated() {
		service.ingest(agentKnowledge(), List.of(new Document(longText(400))));

		List<AgentKnowledgeChunk> parents = insertedParents();

		assertEquals(IntStream.range(0, parents.size()).boxed().collect(Collectors.toList()),
				parents.stream().map(AgentKnowledgeChunk::getChunkIndex).collect(Collectors.toList()),
				"chunkIndex 应当从 0 起连续递增");

		for (AgentKnowledgeChunk parent : parents) {
			assertEquals(KNOWLEDGE_ID + "_" + parent.getChunkIndex(), parent.getParentChunkId());
			assertEquals(KNOWLEDGE_ID, parent.getAgentKnowledgeId());
			assertEquals(AGENT_ID, parent.getAgentId());
			assertEquals(parent.getContent().length(), parent.getCharCount());
		}
	}

	@Test
	void ingest_multipleRawDocuments_parentChunkIdsStayUnique() {
		String text = longText(400);

		service.ingest(agentKnowledge(), List.of(new Document(text), new Document(text)));

		List<AgentKnowledgeChunk> parents = insertedParents();
		Set<String> uniqueIds = new HashSet<>(parents.stream().map(AgentKnowledgeChunk::getParentChunkId).toList());

		assertEquals(parents.size(), uniqueIds.size(), "跨原始文档的 parentChunkId 撞了，会触发唯一键冲突");
		assertEquals(IntStream.range(0, parents.size()).boxed().collect(Collectors.toList()),
				parents.stream().map(AgentKnowledgeChunk::getChunkIndex).collect(Collectors.toList()),
				"父块序号应当在整份知识内连续，而不是每份原始文档重新从 0 开始");
	}

	@Test
	void ingest_blankText_skipsInsertAndReturnsEmpty() {
		List<Document> children = service.ingest(agentKnowledge(), List.of(new Document("   ")));

		assertTrue(children.isEmpty());
		verify(agentKnowledgeChunkMapper, never()).insertBatch(anyList());
	}

	@SuppressWarnings("unchecked")
	private List<AgentKnowledgeChunk> insertedParents() {
		ArgumentCaptor<List<AgentKnowledgeChunk>> captor = ArgumentCaptor.forClass(List.class);
		verify(agentKnowledgeChunkMapper).insertBatch(captor.capture());
		return captor.getValue();
	}

	private static AgentKnowledge agentKnowledge() {
		AgentKnowledge knowledge = new AgentKnowledge();
		knowledge.setId(KNOWLEDGE_ID);
		knowledge.setAgentId(AGENT_ID);
		knowledge.setType(KnowledgeType.DOCUMENT);
		knowledge.setSplitterType(SplitterType.PARENT_CHILD.getValue());
		return knowledge;
	}

	/** 无换行、无空白的中文句子串，保证 trim 不会吃掉字符 */
	private static String longText(int sentenceCount) {
		StringBuilder text = new StringBuilder();
		for (int i = 0; i < sentenceCount; i++) {
			text.append("这是第").append(i).append("句用来验证父子切割行为的测试文本。");
		}
		return text.toString();
	}

	// ---------------------------------------------------------------- 检索扩父

	@Test
	void expandToParents_replacesChildWithParentContent() {
		givenParents(parentChunk("7_0", "父块完整内容"));

		List<Document> expanded = service.expandToParents(List.of(childDocument("子块内容", "7_0")));

		assertEquals(1, expanded.size());
		assertEquals("父块完整内容", expanded.get(0).getText(), "命中子块后应当换成父块正文");
	}

	@Test
	void expandToParents_childrenSharingOneParent_collapseIntoOne() {
		List<Document> hits = List.of(childDocument("子块1", "7_0"), childDocument("子块2", "7_0"),
				childDocument("子块3", "7_0"));
		givenParents(parentChunk("7_0", "父块内容"));

		List<Document> expanded = service.expandToParents(hits);

		assertEquals(1, expanded.size(), "同一个父块被多个子块命中，只应保留一条，否则重复上下文白占 token");
	}

	@Test
	void expandToParents_deduplicationFollowsFirstHitOrder() {
		List<Document> hits = List.of(childDocument("a", "7_1"), childDocument("b", "7_0"), childDocument("c", "7_1"),
				childDocument("d", "7_0"));
		givenParents(parentChunk("7_0", "父块零"), parentChunk("7_1", "父块一"));

		List<Document> expanded = service.expandToParents(hits);

		assertEquals(List.of("父块一", "父块零"), textsOf(expanded),
				"顺序应当由首次命中的先后决定，而不是 parentChunkId 的大小或 Map 的迭代顺序");
	}

	@Test
	void expandToParents_documentWithoutParentChunkId_passesThrough() {
		Document qa = childDocumentWithoutParent("QA 文档");

		List<Document> expanded = service.expandToParents(List.of(qa));

		assertSame(qa, expanded.get(0), "没有 parentChunkId 的文档（QA/FAQ 与其他切割策略）应当原样透传");
	}

	@Test
	void expandToParents_parentNotFound_fallsBackToChildItself() {
		Document child = childDocument("子块内容", "7_9");
		givenParents();

		List<Document> expanded = service.expandToParents(List.of(child));

		assertSame(child, expanded.get(0), "父块查不到时必须退回子块，不能让证据凭空消失");
	}

	@Test
	void expandToParents_childMetadataSurvives() {
		givenParents(parentChunk("7_0", "父块内容"));

		Document expanded = service.expandToParents(List.of(childDocument("子块内容", "7_0"))).get(0);

		// EvidenceRecallNode 会无条件读 agentKnowledgeId，字段缺一个就是 NPE，
		// 而那个 NPE 会被上层 catch 吞成空证据，只表现为"检索质量变差"这种无声故障
		Object knowledgeId = expanded.getMetadata().get(DocumentMetadataConstant.DB_AGENT_KNOWLEDGE_ID);
		assertNotNull(knowledgeId, "扩父后丢了 agentKnowledgeId，下游会 NPE");
		assertEquals(KNOWLEDGE_ID, ((Number) knowledgeId).intValue());
		assertEquals("DOCUMENT", expanded.getMetadata().get(DocumentMetadataConstant.CONCRETE_AGENT_KNOWLEDGE_TYPE),
				"扩父后丢了 concreteAgentKnowledgeType");
		assertEquals("7_0", expanded.getMetadata().get(DocumentMetadataConstant.PARENT_CHUNK_ID));
	}

	@Test
	void expandToParents_emptyInput_returnsEmpty() {
		assertTrue(service.expandToParents(List.of()).isEmpty());
		assertTrue(service.expandToParents(null).isEmpty());
	}

	@SuppressWarnings("unchecked")
	@Test
	void expandToParents_queriesAllParentsInOneBatch() {
		givenParents(parentChunk("7_0", "父块零"), parentChunk("7_1", "父块一"));

		service.expandToParents(List.of(childDocument("a", "7_0"), childDocument("b", "7_1"), childDocument("c", "7_0"),
				childDocument("d", "7_1")));

		ArgumentCaptor<List<String>> captor = ArgumentCaptor.forClass(List.class);
		// verify 不带 times() 默认断言"恰好调用一次"：四个子块必须合并成一条 IN 查询
		verify(agentKnowledgeChunkMapper).selectByParentChunkIds(captor.capture());
		assertEquals(Set.of("7_0", "7_1"), new HashSet<>(captor.getValue()));
	}

	@SafeVarargs
	private void givenParents(AgentKnowledgeChunk... parents) {
		when(agentKnowledgeChunkMapper.selectByParentChunkIds(anyList())).thenReturn(List.of(parents));
	}

	private static List<String> textsOf(List<Document> documents) {
		return documents.stream().map(Document::getText).toList();
	}

	private static Document childDocument(String text, String parentChunkId) {
		Map<String, Object> metadata = new HashMap<>();
		metadata.put(DocumentMetadataConstant.PARENT_CHUNK_ID, parentChunkId);
		metadata.put(DocumentMetadataConstant.DB_AGENT_KNOWLEDGE_ID, KNOWLEDGE_ID);
		metadata.put(DocumentMetadataConstant.CONCRETE_AGENT_KNOWLEDGE_TYPE, "DOCUMENT");
		return new Document(text, metadata);
	}

	private static Document childDocumentWithoutParent(String text) {
		Map<String, Object> metadata = new HashMap<>();
		metadata.put(DocumentMetadataConstant.DB_AGENT_KNOWLEDGE_ID, KNOWLEDGE_ID);
		return new Document(text, metadata);
	}

	private static AgentKnowledgeChunk parentChunk(String parentChunkId, String content) {
		AgentKnowledgeChunk chunk = new AgentKnowledgeChunk();
		chunk.setParentChunkId(parentChunkId);
		chunk.setAgentKnowledgeId(KNOWLEDGE_ID);
		chunk.setAgentId(AGENT_ID);
		chunk.setContent(content);
		chunk.setCharCount(content.length());
		return chunk;
	}

}
