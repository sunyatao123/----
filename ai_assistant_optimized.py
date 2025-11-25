#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI健康助手聊天接口 - 优化版本
"""

import re
import os
import time
from typing import Dict, List, Optional
from student_analyzer import StudentAnalyzer
from ai_model_optimized import OptimizedAIModel

class OptimizedAIHealthAssistant:
    def __init__(self, analyzer: StudentAnalyzer):
        """
        初始化AI健康助手
        
        Args:
            analyzer: 学生数据分析器
        """
        self.analyzer = analyzer
        self.ai_model = OptimizedAIModel()
        self.current_student_id = None
        self.current_student_data = None
        self.current_analysis = None
        self.current_recommendations = None
        self.conversation_history = []
        
        # 性能优化配置
        self.enable_web_search = os.getenv('ENABLE_WEB_SEARCH', 'true').lower() == 'true'
        self.enable_ai_suggestions = os.getenv('ENABLE_AI_SUGGESTIONS', 'true').lower() == 'true'
        self.cache_recommendations = True
        self._recommendation_cache = {}
        # 是否严格以小乐输出为准进行推荐（不做本地/联网补充）
        self.strict_llm_recommendations = True
        
        # 常见问题模板
        self.question_templates = {
            'greeting': [
                "你好", "hi", "hello", "开始", "小乐"
            ],
            'speed': [
                "跑得更快", "提高速度", "跑步速度", "50米", "短跑"
            ],
            'endurance': [
                "耐力", "长跑", "800米", "1000米", "持久力"
            ],
            'strength': [
                "力量", "肌肉", "引体向上", "仰卧起坐", "力量训练"
            ],
            'flexibility': [
                "柔韧性", "拉伸", "坐位体前屈", "灵活性"
            ],
            'jumping': [
                "跳远", "立定跳远", "跳跃", "弹跳力"
            ],
            'coordination': [
                "协调性", "跳绳", "平衡", "协调"
            ],
            'overall': [
                "整体", "综合", "全面", "总体", "我的情况"
            ]
        }
    
    def set_student(self, student_id: str) -> Dict:
        """
        设置当前学生
        
        Args:
            student_id: 学生编号
            
        Returns:
            设置结果
        """
        student_data = self.analyzer.get_student_data(student_id)
        if not student_data:
            return {
                'success': False,
                'message': f'未找到学生编号为 {student_id} 的数据'
            }
        
        self.current_student_id = student_id
        self.current_student_data = student_data
        self.current_analysis = self.analyzer.analyze_physical_fitness(student_data)
        self.current_recommendations = self.analyzer.recommend_actions(self.current_analysis)
        # 关键：每次登录时重置对话历史
        self.conversation_history = []
        
        # 清空缓存
        self._recommendation_cache.clear()
        
        return {
            'success': True,
            'message': f'已加载学生 {student_id} 的数据',
            'student_info': {
                'id': student_id,
                'gender': student_data['性别'],
                'grade': self.analyzer.get_grade_level(student_data['年级编号']),
                'total_score': student_data['总分'],
                'total_level': student_data['总分等级']
            }
        }
    
    def chat(self, message: str) -> Dict:
        """
        处理用户消息 - 优化版本
        
        Args:
            message: 用户输入的消息
            
        Returns:
            回复结果
        """
        if not self.current_student_id:
            return {
                'type': 'error',
                'message': '请先输入学生编号进行登录',
                'suggestions': ['请输入你的学生编号开始分析']
            }
        
        start_time = time.time()
        
        # 添加用户消息到对话历史
        self.conversation_history.append({"role": "user", "content": message})
        
        try:
            if os.getenv('DEBUG_AI', '1') == '1':
                print(f"[AI] 开始处理消息: {message}")
            
            # 使用优化的AI模型一次性生成回复和元数据
            ai_result = self.ai_model.generate_response_with_recommendations(
                user_message=message,
                student_analysis=self.current_analysis,
                recommended_actions=self.current_recommendations,
                conversation_history=self.conversation_history
            )
            
            # 添加AI回复到对话历史
            self.conversation_history.append({"role": "assistant", "content": ai_result['message']})
            
            # 获取推荐动作
            relevant_actions = []
            if ai_result['need_recommendations']:
                explicit_action = self._extract_explicit_action_name(message)
                llm_actions = ai_result.get('recommended_actions', []) or []
                if self.strict_llm_recommendations:
                    # 严格模式：仅使用小乐给出的动作名进行映射；
                    # 规则：内部最多5条、外部最多3条，内部优先展示
                    relevant_actions = self._map_llm_actions_to_library(
                        llm_actions,
                        question_type=ai_result.get('question_type'),
                        user_message=message,
                        internal_limit=5,
                        external_limit=3,
                        prefer_internal_first=True
                    )
                else:
                    # 兼容模式：若LLM未给或映射为空，则走原有缓存推荐
                    if llm_actions:
                        relevant_actions = self._map_llm_actions_to_library(llm_actions)
                    if not relevant_actions:
                        relevant_actions = self._get_cached_recommendations(
                            message,
                            ai_result['question_type'],
                            explicit_action
                        )
            
            # 生成快捷建议
            suggestions = self._generate_suggestions(ai_result['question_type'])
            
            # 获取AI联想问题（如果启用）
            ai_suggestions = []
            if self.enable_ai_suggestions and ai_result['ai_suggestions']:
                ai_suggestions = ai_result['ai_suggestions']
            
            processing_time = time.time() - start_time
            if os.getenv('DEBUG_AI', '1') == '1':
                print(f"[AI] 处理完成，耗时: {processing_time:.2f}秒")
                print(f"[AI] 推荐动作数量: {len(relevant_actions)}")
                print(f"[AI] AI建议数量: {len(ai_suggestions)}")
            
            return {
                'type': ai_result['question_type'],
                'message': ai_result['message'],
                'recommendations': relevant_actions,
                'suggestions': suggestions,
                'ai_suggestions': ai_suggestions
            }
            
        except Exception as e:
            print(f"AI模型调用失败: {e}")
            # 回退到规则基础回复
            return self._fallback_response(message)
    
    def _get_cached_recommendations(self, message: str, question_type: str, explicit_action: Optional[str] = None) -> List[Dict]:
        """获取缓存的推荐动作（支持显式动作优先 + 会话上下文本地检索）"""
        # 生成缓存键（包含显式动作与最近用户上下文，避免助教回复干扰）
        cache_suffix = explicit_action.lower().strip() if explicit_action else ""
        recent_user_msgs = []
        for m in reversed(self.conversation_history):
            if m.get("role") == "user":
                recent_user_msgs.append(m.get("content", "").strip().lower()[:60])
            if len(recent_user_msgs) >= 5:
                break
        history_tail = "|".join(reversed(recent_user_msgs))
        cache_key = f"{question_type}|{cache_suffix}|{message.strip().lower()}|{history_tail}"
        
        # 检查缓存
        if self.cache_recommendations and cache_key in self._recommendation_cache:
            if os.getenv('DEBUG_AI', '1') == '1':
                print(f"[CACHE] 使用缓存推荐: {cache_key}")
            return self._recommendation_cache[cache_key]
        
        # 生成新的推荐
        if os.getenv('DEBUG_AI', '1') == '1':
            print(f"[CACHE] 生成新推荐: {cache_key}")
        
        # 先获取本地推荐（基于体测素质）
        local_actions = self._get_relevant_actions(question_type, explicit_action)
        # 基于对话上下文在本地动作库中检索
        contextual_local = self._get_contextual_local_recommendations(question_type, explicit_action)
        
        # 如果需要网络搜索且启用
        web_actions = []
        if self.enable_web_search and len(local_actions) + len(contextual_local) < 5:
            web_actions = self._get_web_recommendations(message, question_type, explicit_action)
        
        # 合并推荐
        merged_local = self._merge_recommendations(contextual_local, local_actions, explicit_action)
        merged_actions = self._merge_recommendations(merged_local, web_actions, explicit_action)
        
        # 缓存结果
        if self.cache_recommendations:
            self._recommendation_cache[cache_key] = merged_actions
        
        return merged_actions
    
    def _get_relevant_actions(self, question_type: str, explicit_action: Optional[str] = None) -> List[Dict]:
        """根据问题类型获取相关推荐动作；若有显式动作名则优先匹配"""
        if not self.current_recommendations:
            return []
        
        type_mapping = {
            'speed': ['速度', '爆发力'],
            'endurance': ['耐力', '心肺功能'],
            'strength': ['力量', '核心'],
            'flexibility': ['柔韧性'],
            'jumping': ['爆发力'],
            'coordination': ['协调性'],
            'overall': []  # 整体情况返回所有推荐
        }
        
        target_qualities = type_mapping.get(question_type, [])
        
        if question_type == 'overall':
            base = self.current_recommendations[:5]
            return self._boost_explicit_action(base, explicit_action)
        
        # 先收集符合素质的
        relevant_actions = []
        for action in self.current_recommendations:
            if any(quality in action.get('target_quality', '') for quality in target_qualities):
                relevant_actions.append(action)
                if len(relevant_actions) >= 6:
                    break
        # 若有显式动作名，尝试将其置顶
        return self._boost_explicit_action(relevant_actions, explicit_action)
    
    def _get_web_recommendations(self, message: str, question_type: str, explicit_action: Optional[str] = None) -> List[Dict]:
        """获取网络推荐（异步或缓存），包含显式动作关键词以提升命中"""
        try:
            # 生成搜索Query
            keywords = {
                'speed': '短跑 提速 频率 爆发力 训练 视频',
                'endurance': '耐力 长跑 心肺 有氧 训练 视频',
                'strength': '力量 体能 深蹲 俯卧撑 训练 视频',
                'flexibility': '柔韧 拉伸 体前屈 训练 视频',
                'coordination': '协调 跳绳 步频 平衡 训练 视频',
                'jumping': '弹跳 立定跳远 爆发 跳跃 训练 视频',
                'overall': '学生 体测 综合 训练 视频'
            }
            explicit_part = f" {explicit_action} " if explicit_action else " "
            query = f"{message}{explicit_part}{keywords.get(question_type, '体测 训练 视频')}"
            
            # 调用网络搜索（设置较短的超时时间）
            web_items = self.analyzer.search_external_videos(query, max_results=3)
            
            # 转换为统一格式
            web_actions = []
            for it in web_items:
                web_actions.append({
                    'action_name': it['action_name'],
                    'description': it.get('description', ''),
                    'sets': '-',
                    'duration': '-',
                    'rest_time': '-',
                    'video_path': it.get('video_url'),
                    'target_quality': question_type,
                    'grade': '外部',
                    'source': 'web'
                })
            
            return self._boost_explicit_action(web_actions, explicit_action)
            
        except Exception as e:
            if os.getenv('DEBUG_AI', '1') == '1':
                print(f"[WEB] 网络搜索失败: {e}")
            return []
    
    def _merge_recommendations(self, local_actions: List[Dict], web_actions: List[Dict], explicit_action: Optional[str] = None) -> List[Dict]:
        """合并本地和网络推荐，并将显式动作置顶"""
        merged = []
        seen = set()
        
        # 优先添加本地推荐
        for action in local_actions:
            if action['action_name'] not in seen:
                merged.append(action)
                seen.add(action['action_name'])
                if len(merged) >= 6:  # 限制总数
                    return merged
        
        # 添加网络推荐
        for action in web_actions:
            if action['action_name'] not in seen:
                merged.append(action)
                seen.add(action['action_name'])
                if len(merged) >= 6:
                    break
        # 若有显式动作名，置顶
        return self._boost_explicit_action(merged, explicit_action)

    def _map_llm_actions_to_library(self, llm_actions: List[str], question_type: Optional[str] = None, user_message: Optional[str] = None, internal_limit: int = 5, external_limit: int = 3, prefer_internal_first: bool = True) -> List[Dict]:
        """严格将小乐给出的动作名映射到：
        - 内部（最多internal_limit条，仅包含有本地视频的项）
        - 外部（最多external_limit条，基于动作名联网搜索）
        返回时若prefer_internal_first，则内部在前、外部在后，总数<= internal_limit+external_limit。
        如果LLM返回的动作名无法匹配，会基于question_type从动作库中查找相关动作作为回退。"""
        # 动作别名归一化（仅映射确定对应的别名，通用名称由回退机制处理）
        alias_map = {
            '熊爬': '大象爬行',
            '蜘蛛爬行': '大象爬行',
            '箭步跳': '弓箭步跳',
            '弓步跳': '弓箭步跳'
        }
        
        df = getattr(self.analyzer, 'action_df', None)
        if df is None or df.empty:
            df = None
        
        # 限定年级阶段
        sub = None
        if df is not None:
            grade_id = self.current_analysis['grade']
            stage = self.analyzer.get_grade_stage_for_actions(grade_id)
            sub = df[df['年级'].isin([stage, '无限制'])].copy()

        internal_results: List[Dict] = []
        external_results: List[Dict] = []
        
        # 如果LLM返回了动作名，尝试匹配
        if llm_actions:
            normalized_actions = [alias_map.get(name, name) for name in llm_actions]
            # 内部检索：仅收集有本地视频的项
            for name in normalized_actions:
                target = None
                # 精确匹配
                if sub is not None:
                    exact = sub[sub['动作名称'] == name]
                    if exact is not None and not exact.empty:
                        target = exact.iloc[0]
                    else:
                        # 包含匹配（忽略大小写）
                        lowered = name.lower()
                        contains = sub[sub['动作名称'].str.lower().str.contains(lowered, na=False)]
                        if contains is not None and not contains.empty:
                            target = contains.iloc[0]
                if target is not None:
                    action_name = target['动作名称']
                    item = {
                        'action_name': action_name,
                        'description': target.get('动作说明', ''),
                        'sets': target.get('组数', '-'),
                        'duration': target.get('时长次数', '-'),
                        'rest_time': target.get('间歇时间', '-'),
                        'video_path': target.get('movie_path', ''),
                        'target_quality': target.get('适用素质', ''),
                        'grade': target.get('年级', '无限制'),
                        'source': 'local'
                    }
                    # 仅当有本地视频时计入内部
                    if item['video_path'] and str(item['video_path']).strip() != '':
                        # 检查是否已存在（避免重复）
                        if not any(it['action_name'] == action_name for it in internal_results):
                            internal_results.append(item)
            
            # 外部检索：遍历动作名，联网取视频（不与内部URL重复）
            if self.enable_web_search and external_limit > 0:
                for name in normalized_actions:
                    if len(external_results) >= external_limit:
                        break
                    web_item = self._search_single_action_video(name, question_type, user_message)
                    if not web_item or not web_item.get('video_path'):
                        continue
                    # 避免与内部重复URL
                    dup = False
                    for it in internal_results:
                        if it.get('video_path') == web_item.get('video_path'):
                            dup = True
                            break
                    if dup:
                        continue
                    external_results.append({
                        'action_name': web_item.get('title') or name,
                        'description': web_item.get('description', ''),
                        'sets': '-',
                        'duration': '-',
                        'rest_time': '-',
                        'video_path': web_item.get('video_path'),
                        'target_quality': question_type or '',
                        'grade': '外部',
                        'source': 'web',
                        'original_action': name
                    })
        
        # 回退机制：如果LLM动作名无法匹配或内部结果为空，基于question_type从动作库查找
        if len(internal_results) == 0 and question_type and sub is not None:
            type_mapping = {
                'speed': ['速度', '爆发力'],
                'endurance': ['耐力', '心肺功能'],
                'strength': ['力量', '核心'],
                'flexibility': ['柔韧'],  # 注意：动作库中是'柔韧'，不是'柔韧性'
                'jumping': ['爆发力'],
                'coordination': ['协调性'],
                'overall': []
            }
            
            target_qualities = type_mapping.get(question_type, [])
            if target_qualities:
                # 根据适用素质筛选动作
                for quality in target_qualities:
                    if len(internal_results) >= internal_limit:
                        break
                    quality_actions = sub[sub['适用素质'].str.contains(quality, na=False)]
                    for _, action in quality_actions.iterrows():
                        if len(internal_results) >= internal_limit:
                            break
                        video_path = action.get('movie_path', '')
                        # 仅当有本地视频时计入
                        if video_path and str(video_path).strip() != '':
                            action_name = action['动作名称']
                            # 检查是否已存在（避免重复）
                            if not any(it['action_name'] == action_name for it in internal_results):
                                internal_results.append({
                                    'action_name': action_name,
                                    'description': action.get('动作说明', ''),
                                    'sets': action.get('组数', '-'),
                                    'duration': action.get('时长次数', '-'),
                                    'rest_time': action.get('间歇时间', '-'),
                                    'video_path': video_path,
                                    'target_quality': action.get('适用素质', ''),
                                    'grade': action.get('年级', '无限制'),
                                    'source': 'local'
                                })
        
        # 截断并合并
        internal_cut = internal_results[:max(0, internal_limit)]
        external_cut = external_results[:max(0, external_limit)]
        if os.getenv('DEBUG_AI', '1') == '1':
            try:
                action_source = ','.join(llm_actions) if llm_actions else 'question_type回退'
                print(f"[RECO] 内部命中={len(internal_cut)} 外部命中={len(external_cut)} 源自: {action_source}")
            except Exception:
                pass
        if prefer_internal_first:
            return (internal_cut + external_cut)[:internal_limit + external_limit]
        return (external_cut + internal_cut)[:internal_limit + external_limit]

    def _search_single_action_video(self, action_name: str, question_type: Optional[str], user_message: Optional[str]) -> Optional[Dict]:
        """针对单个动作名执行联网搜索，返回首个视频结果。"""
        try:
            keywords = {
                'speed': '短跑 提速 频率 爆发力 训练 视频',
                'endurance': '耐力 长跑 心肺 有氧 训练 视频',
                'strength': '力量 体能 深蹲 俯卧撑 训练 视频',
                'flexibility': '柔韧 拉伸 体前屈 训练 视频',
                'coordination': '协调 跳绳 步频 平衡 训练 视频',
                'jumping': '弹跳 立定跳远 爆发 跳跃 训练 视频',
                'overall': '学生 体测 综合 训练 视频'
            }
            qk = keywords.get(question_type, '体测 训练 视频')
            base = f"{action_name} {qk}"
            if user_message:
                base = f"{action_name} {user_message} {qk}"
            web_items = self.analyzer.search_external_videos(base, max_results=3)
            if not web_items:
                return None
            it = web_items[0]
            return {
                'video_path': it.get('video_url'),
                'description': it.get('description', ''),
                'title': it.get('action_name')
            }
        except Exception:
            return None

    def _get_contextual_local_recommendations(self, question_type: str, explicit_action: Optional[str]) -> List[Dict]:
        """结合会话历史与题型，在本地动作库（Excel/视频路径）中检索匹配项。"""
        try:
            # 构造检索词
            terms = set()
            if explicit_action:
                terms.add(explicit_action)
            # 最近3条用户或助手内容中的关键词（简单基于中文词边界、去除空白）
            for msg in self.conversation_history[-3:]:
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                for t in ["速度", "爆发力", "耐力", "柔韧", "协调", "跳跃", "弓箭步", "高抬腿", "跳绳", "深蹲"]:
                    if t in content:
                        terms.add(t)
            # 题型映射的素质词
            type_map = {
                'speed': ["速度", "爆发力"],
                'endurance': ["耐力", "心肺"],
                'strength': ["力量", "核心"],
                'flexibility': ["柔韧"],
                'coordination': ["协调"],
                'jumping': ["爆发", "跳跃"],
                'overall': []
            }
            for w in type_map.get(question_type, []):
                terms.add(w)

            # 没有有效检索词则返回空
            if not terms:
                return []

            # 从动作库DataFrame中检索
            df = getattr(self.analyzer, 'action_df', None)
            if df is None or df.empty:
                return []
            # 限定年级阶段
            grade_id = self.current_analysis['grade']
            stage = self.analyzer.get_grade_stage_for_actions(grade_id)
            stage_mask = df['年级'].isin([stage, '无限制'])
            sub = df[stage_mask].copy()

            scored: List[Dict] = []
            for _, row in sub.iterrows():
                name = str(row.get('动作名称', ''))
                desc = str(row.get('动作说明', ''))
                qual = str(row.get('适用素质', ''))
                score = 0
                # 显式动作强加权
                if explicit_action and explicit_action.lower() in name.lower():
                    score += 10
                # 关键词匹配计分
                for term in terms:
                    if term and (term in name or term in qual or term in desc):
                        score += 2
                if score > 0:
                    scored.append({
                        'action_name': name,
                        'description': desc,
                        'sets': row.get('组数', '-'),
                        'duration': row.get('时长次数', '-'),
                        'rest_time': row.get('间歇时间', '-'),
                        'video_path': row.get('movie_path', ''),
                        'target_quality': qual,
                        'grade': row.get('年级', '无限制'),
                        'source': 'local_context',
                        'match_score': score
                    })
            if not scored:
                return []
            # 排序与截断
            scored.sort(key=lambda x: x['match_score'], reverse=True)
            # 去掉辅助字段
            for it in scored:
                it.pop('match_score', None)
            return scored[:6]
        except Exception:
            return []

    def _extract_explicit_action_name(self, message: str) -> Optional[str]:
        """从用户消息中提取显式动作名称（简单基于常见动作词库与引号内文本）"""
        msg = message.strip()
        # 引号/书名号中的词优先
        m = re.search(r'[“\"《](.+?)[”\"》]', msg)
        if m:
            return m.group(1).strip()
        # 常见动作关键词粗略提取
        candidates = [
            '弓箭步跳', '弓箭步', '原地高抬腿', '立定跳远', '深蹲', '台阶交换腿跳', '波比跳',
            '快频步', '正面异侧手触脚', '背后接球', '靠墙静蹲'
        ]
        for name in candidates:
            if name in msg:
                return name
        return None

    def _boost_explicit_action(self, actions: List[Dict], explicit_action: Optional[str]) -> List[Dict]:
        """将显式动作（若存在且匹配到）置顶；若无匹配则原序返回"""
        if not explicit_action or not actions:
            return actions
        explicit_lower = explicit_action.lower()
        # 分为匹配与不匹配两组
        matched = [a for a in actions if explicit_lower in a.get('action_name', '').lower()]
        unmatched = [a for a in actions if explicit_lower not in a.get('action_name', '').lower()]
        boosted = matched + unmatched
        # 限制总数
        return boosted[:6]
    
    def _generate_suggestions(self, question_type: str) -> List[str]:
        """根据问题类型生成快捷建议"""
        suggestions_map = {
            'speed': ['如何提高耐力？', '力量训练建议', '查看其他建议'],
            'endurance': ['如何提高速度？', '力量训练建议', '查看其他建议'],
            'strength': ['如何提高柔韧性？', '耐力训练建议', '查看其他建议'],
            'flexibility': ['如何提高力量？', '协调性训练', '查看其他建议'],
            'jumping': ['如何提高速度？', '力量训练建议', '查看其他建议'],
            'coordination': ['如何提高耐力？', '柔韧性训练', '查看其他建议'],
            'overall': ['如何提高速度？', '耐力训练建议', '力量训练建议', '柔韧性训练', '协调性训练'],
            'general': ['查看我的整体情况', '如何提高速度？', '耐力训练建议', '力量训练建议']
        }
        
        return suggestions_map.get(question_type, [
            '查看我的整体情况',
            '如何提高速度？',
            '耐力训练建议',
            '力量训练建议'
        ])
    
    def _fallback_response(self, message: str) -> Dict:
        """回退到规则基础回复"""
        message_lower = message.lower().strip()
        
        if self._is_greeting(message_lower):
            return self._handle_greeting()
        elif self._is_speed_related(message_lower):
            return self._handle_speed_question()
        elif self._is_endurance_related(message_lower):
            return self._handle_endurance_question()
        elif self._is_strength_related(message_lower):
            return self._handle_strength_question()
        elif self._is_flexibility_related(message_lower):
            return self._handle_flexibility_question()
        elif self._is_jumping_related(message_lower):
            return self._handle_jumping_question()
        elif self._is_coordination_related(message_lower):
            return self._handle_coordination_question()
        elif self._is_overall_question(message_lower):
            return self._handle_overall_question()
        else:
            return self._handle_general_question(message)
    
    # 以下方法保持与原版本相同
    def _is_greeting(self, message: str) -> bool:
        """检查是否为问候语"""
        return any(greeting in message for greeting in self.question_templates['greeting'])
    
    def _is_speed_related(self, message: str) -> bool:
        """检查是否与速度相关"""
        return any(keyword in message for keyword in self.question_templates['speed'])
    
    def _is_endurance_related(self, message: str) -> bool:
        """检查是否与耐力相关"""
        return any(keyword in message for keyword in self.question_templates['endurance'])
    
    def _is_strength_related(self, message: str) -> bool:
        """检查是否与力量相关"""
        return any(keyword in message for keyword in self.question_templates['strength'])
    
    def _is_flexibility_related(self, message: str) -> bool:
        """检查是否与柔韧性相关"""
        return any(keyword in message for keyword in self.question_templates['flexibility'])
    
    def _is_jumping_related(self, message: str) -> bool:
        """检查是否与跳跃相关"""
        return any(keyword in message for keyword in self.question_templates['jumping'])
    
    def _is_coordination_related(self, message: str) -> bool:
        """检查是否与协调性相关"""
        return any(keyword in message for keyword in self.question_templates['coordination'])
    
    def _is_overall_question(self, message: str) -> bool:
        """检查是否为整体情况询问"""
        return any(keyword in message for keyword in self.question_templates['overall'])
    
    def _handle_greeting(self) -> Dict:
        """处理问候语"""
        return {
            'type': 'greeting',
            'message': f'你好呀！我是你的AI健康助教小乐~\n\n根据你的体测数据分析，你的总分是{self.current_analysis["total_score"]}分，整体水平为{self.current_analysis["overall_assessment"]}。\n\n我可以回答你关于运动、健康和体测的各种问题。你可以直接输入问题，或者点击下面的快捷问题开始聊天哦！',
            'suggestions': [
                '我怎么才能跑得更快？',
                '如何提高我的耐力？',
                '我的力量训练建议',
                '查看我的整体情况',
                '推荐训练动作'
            ]
        }
    
    def _handle_speed_question(self) -> Dict:
        """处理速度相关问题"""
        speed_score = self.current_analysis['scores'].get('50米跑', 0)
        
        if speed_score < 70:
            message = f"你的50米跑成绩是{speed_score}分，还有提升空间！\n\n提高跑步速度需要循序渐进的训练，下面是一些小建议：\n\n1. 每周进行2-3次间歇跑训练\n2. 加强腿部力量练习\n3. 保持正确的跑步姿势\n4. 保证充足的休息和营养"
        else:
            message = f"你的50米跑成绩是{speed_score}分，表现不错！\n\n要继续提升速度，建议：\n\n1. 增加爆发力训练\n2. 进行短距离冲刺练习\n3. 加强核心力量训练"
        
        # 推荐相关动作
        speed_actions = [action for action in self.current_recommendations 
                        if '速度' in action.get('target_quality', '') or '爆发力' in action.get('target_quality', '')]
        
        return {
            'type': 'advice',
            'message': message,
            'recommendations': speed_actions[:3],
            'suggestions': ['如何提高耐力？', '力量训练建议', '查看其他建议']
        }
    
    def _handle_endurance_question(self) -> Dict:
        """处理耐力相关问题"""
        endurance_scores = []
        for key in ['800米跑', '1000米跑', '肺活量']:
            if key in self.current_analysis['scores']:
                endurance_scores.append((key, self.current_analysis['scores'][key]))
        
        if not endurance_scores:
            message = "没有找到你的耐力相关测试数据。"
        else:
            avg_score = sum(score for _, score in endurance_scores) / len(endurance_scores)
            message = f"你的耐力相关项目平均得分是{avg_score:.1f}分。\n\n"
            
            if avg_score < 70:
                message += "耐力需要加强！建议：\n\n1. 进行有氧运动训练\n2. 逐步增加跑步距离\n3. 控制跑步节奏\n4. 加强心肺功能训练"
            else:
                message += "耐力表现良好！继续提升建议：\n\n1. 增加长距离训练\n2. 进行变速跑练习\n3. 加强核心稳定性"
        
        # 推荐相关动作
        endurance_actions = [action for action in self.current_recommendations 
                           if '耐力' in action.get('target_quality', '') or '心肺功能' in action.get('target_quality', '')]
        
        return {
            'type': 'advice',
            'message': message,
            'recommendations': endurance_actions[:3],
            'suggestions': ['如何提高速度？', '力量训练建议', '查看其他建议']
        }
    
    def _handle_strength_question(self) -> Dict:
        """处理力量相关问题"""
        strength_scores = []
        for key in ['引体向上', '一分钟仰卧起坐', '立定跳远']:
            if key in self.current_analysis['scores']:
                strength_scores.append((key, self.current_analysis['scores'][key]))
        
        if not strength_scores:
            message = "没有找到你的力量相关测试数据。"
        else:
            avg_score = sum(score for _, score in strength_scores) / len(strength_scores)
            message = f"你的力量相关项目平均得分是{avg_score:.1f}分。\n\n"
            
            if avg_score < 70:
                message += "力量需要加强！建议：\n\n1. 进行自重训练\n2. 加强核心力量\n3. 循序渐进增加强度\n4. 注意动作标准性"
            else:
                message += "力量表现不错！继续提升建议：\n\n1. 增加训练强度\n2. 进行复合动作训练\n3. 加强爆发力训练"
        
        # 推荐相关动作
        strength_actions = [action for action in self.current_recommendations 
                          if '力量' in action.get('target_quality', '') or '核心' in action.get('target_quality', '')]
        
        return {
            'type': 'advice',
            'message': message,
            'recommendations': strength_actions[:3],
            'suggestions': ['如何提高柔韧性？', '耐力训练建议', '查看其他建议']
        }
    
    def _handle_flexibility_question(self) -> Dict:
        """处理柔韧性相关问题"""
        flexibility_score = self.current_analysis['scores'].get('坐位体前屈', 0)
        
        if flexibility_score < 70:
            message = f"你的柔韧性得分是{flexibility_score}分，需要加强！\n\n提高柔韧性建议：\n\n1. 每天进行拉伸练习\n2. 动作要缓慢到位\n3. 保持呼吸顺畅\n4. 坚持长期训练"
        else:
            message = f"你的柔韧性得分是{flexibility_score}分，表现良好！\n\n继续提升建议：\n\n1. 增加拉伸时间\n2. 尝试更高级的拉伸动作\n3. 结合动态拉伸"
        
        # 推荐相关动作
        flexibility_actions = [action for action in self.current_recommendations 
                             if '柔韧性' in action.get('target_quality', '')]
        
        return {
            'type': 'advice',
            'message': message,
            'recommendations': flexibility_actions[:3],
            'suggestions': ['如何提高力量？', '协调性训练', '查看其他建议']
        }
    
    def _handle_jumping_question(self) -> Dict:
        """处理跳跃相关问题"""
        jumping_score = self.current_analysis['scores'].get('立定跳远', 0)
        
        if jumping_score < 70:
            message = f"你的立定跳远得分是{jumping_score}分，还有提升空间！\n\n提高跳跃能力建议：\n\n1. 加强腿部力量训练\n2. 练习爆发力动作\n3. 改善起跳技术\n4. 增加核心力量"
        else:
            message = f"你的立定跳远得分是{jumping_score}分，表现不错！\n\n继续提升建议：\n\n1. 增加爆发力训练\n2. 练习更复杂的跳跃动作\n3. 加强协调性训练"
        
        # 推荐相关动作
        jumping_actions = [action for action in self.current_recommendations 
                         if '爆发力' in action.get('target_quality', '')]
        
        return {
            'type': 'advice',
            'message': message,
            'recommendations': jumping_actions[:3],
            'suggestions': ['如何提高速度？', '力量训练建议', '查看其他建议']
        }
    
    def _handle_coordination_question(self) -> Dict:
        """处理协调性相关问题"""
        coordination_score = self.current_analysis['scores'].get('一分钟跳绳', 0)
        
        if coordination_score < 70:
            message = f"你的协调性得分是{coordination_score}分，需要加强！\n\n提高协调性建议：\n\n1. 进行跳绳练习\n2. 练习平衡动作\n3. 进行节奏训练\n4. 增加身体控制练习"
        else:
            message = f"你的协调性得分是{coordination_score}分，表现良好！\n\n继续提升建议：\n\n1. 尝试更复杂的跳绳动作\n2. 进行多方向移动训练\n3. 加强反应速度训练"
        
        # 推荐相关动作
        coordination_actions = [action for action in self.current_recommendations 
                              if '协调性' in action.get('target_quality', '')]
        
        return {
            'type': 'advice',
            'message': message,
            'recommendations': coordination_actions[:3],
            'suggestions': ['如何提高耐力？', '柔韧性训练', '查看其他建议']
        }
    
    def _handle_overall_question(self) -> Dict:
        """处理整体情况询问"""
        advice = self.analyzer.generate_advice(self.current_analysis, self.current_recommendations)
        
        return {
            'type': 'overall',
            'message': advice,
            'recommendations': self.current_recommendations[:5],
            'suggestions': [
                '如何提高速度？',
                '耐力训练建议', 
                '力量训练建议',
                '柔韧性训练',
                '协调性训练'
            ]
        }
    
    def _handle_general_question(self, message: str) -> Dict:
        """处理一般性问题"""
        return {
            'type': 'general',
            'message': '我理解你的问题，但可能需要更具体的信息。你可以问我关于：\n\n• 如何提高跑步速度\n• 如何增强耐力\n• 力量训练建议\n• 柔韧性训练\n• 协调性训练\n• 查看你的整体体测情况',
            'suggestions': [
                '查看我的整体情况',
                '如何提高速度？',
                '耐力训练建议',
                '力量训练建议'
            ]
        }
