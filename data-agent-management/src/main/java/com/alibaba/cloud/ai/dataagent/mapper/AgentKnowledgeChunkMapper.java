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
package com.alibaba.cloud.ai.dataagent.mapper;

import com.alibaba.cloud.ai.dataagent.entity.AgentKnowledgeChunk;
import org.apache.ibatis.annotations.*;

import java.util.List;

@Mapper
public interface AgentKnowledgeChunkMapper {

	/**
	 * 批量插入父块。使用单条多行 INSERT，MySQL 单语句本身原子，无需外层事务。
	 */
	@Insert("""
			<script>
			INSERT INTO agent_knowledge_chunk
			    (parent_chunk_id, agent_knowledge_id, agent_id, chunk_index, content, char_count)
			VALUES
			    <foreach collection="list" item="item" separator=",">
			        (#{item.parentChunkId}, #{item.agentKnowledgeId}, #{item.agentId},
			         #{item.chunkIndex}, #{item.content}, #{item.charCount})
			    </foreach>
			</script>
			""")
	int insertBatch(@Param("list") List<AgentKnowledgeChunk> list);

	/**
	 * 按父块业务ID批量回查父块。检索命中子块后用它换回父块全文。
	 */
	@Select("""
			<script>
			SELECT * FROM agent_knowledge_chunk
			WHERE parent_chunk_id IN
			<foreach collection="ids" item="id" open="(" separator="," close=")">
			    #{id}
			</foreach>
			</script>
			""")
	List<AgentKnowledgeChunk> selectByParentChunkIds(@Param("ids") List<String> ids);

	/**
	 * 按知识ID物理删除父块。返回影响行数，0 行视为成功（幂等）。
	 */
	@Delete("""
			DELETE FROM agent_knowledge_chunk WHERE agent_knowledge_id = #{agentKnowledgeId}
			""")
	int deleteByAgentKnowledgeId(@Param("agentKnowledgeId") Integer agentKnowledgeId);

}
