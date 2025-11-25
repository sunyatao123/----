#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI健康助手Web应用 - 性能优化版本
"""

from flask import Flask, render_template, request, jsonify, send_file
from flask import Response
from flask_cors import CORS
import os
import json
import time
from student_analyzer import StudentAnalyzer
from ai_assistant_optimized import OptimizedAIHealthAssistant
from performance_config import PerformanceConfig

app = Flask(__name__)
CORS(app)

# 初始化分析器和AI助手
analyzer = StudentAnalyzer('学生数据.xlsx', '动作库列表.xlsx')
ai_assistant = OptimizedAIHealthAssistant(analyzer)
config = PerformanceConfig()

# 性能监控装饰器
def monitor_performance(func):
    """性能监控装饰器"""
    def wrapper(*args, **kwargs):
        if config.ENABLE_PERFORMANCE_LOGGING:
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            print(f"[PERF] {func.__name__} 耗时: {end_time - start_time:.2f}秒")
            return result
        else:
            return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper

# 实验性：流式输出接口（基于Server-Sent Events / text/event-stream）
@app.route('/api/chat/stream', methods=['POST'])
@monitor_performance
def chat_stream():
    try:
        data = request.get_json()
        message = data.get('message', '').strip()
        if not message:
            return jsonify({'success': False, 'message': '请输入消息'}), 400

        # 直接流式调用底层模型
        def generate():
            try:
                # 确保已登录学生；若未登录则直接返回错误
                if not ai_assistant.current_student_id:
                    yield "data: 请先输入学生编号进行登录\n\n"
                    yield "data: [DONE]\n\n"
                    return

                # 先将用户消息加入对话历史，保持与普通chat一致
                ai_assistant.conversation_history.append({"role": "user", "content": message})

                # 使用优化的流式生成
                stream = ai_assistant.ai_model.generate_response_stream_optimized(
                    user_message=message,
                    student_analysis=ai_assistant.current_analysis,
                    recommended_actions=ai_assistant.current_recommendations,
                    conversation_history=ai_assistant.conversation_history
                )

                full = []
                for delta in stream:
                    if delta:
                        full.append(delta)
                        yield f"data: {delta}\n\n"
                
                # 将完整助手回复写入历史
                final_text = ''.join(full).strip()
                if final_text:
                    ai_assistant.conversation_history.append({"role": "assistant", "content": final_text})
                yield "data: [DONE]\n\n"
            except Exception as e:
                yield f"data: 流式输出失败: {str(e)}\n\n"
                yield "data: [DONE]\n\n"

        return Response(generate(), mimetype='text/event-stream')
    except Exception as e:
        return jsonify({'success': False, 'message': f'流式输出失败: {str(e)}'}), 500

@app.route('/api/deepresearch', methods=['POST'])
@app.route('/api/deepreserch', methods=['POST'])  # 兼容拼写
@monitor_performance
def deepresearch():
    """基于联网搜索的带引用总结。"""
    try:
        data = request.get_json() or {}
        query = (data.get('query') or '').strip()
        max_results = int(data.get('max_results') or 6)
        if not query:
            return jsonify({
                'success': False,
                'message': '请提供query'
            }), 400

        # 联网检索
        sources = analyzer.web_search(query, max_results=max_results)
        # 生成总结（带引用）
        result = ai_assistant.ai_model.summarize_with_citations(query, sources)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'success': False, 'message': f'deepresearch失败: {str(e)}'}), 500

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/api/login', methods=['POST'])
@monitor_performance
def login():
    """学生登录接口"""
    try:
        data = request.get_json()
        student_id = data.get('student_id')
        
        if not student_id:
            return jsonify({
                'success': False,
                'message': '请输入学生编号'
            }), 400
        
        # 设置学生数据
        result = ai_assistant.set_student(student_id)
        
        if result['success']:
            return jsonify({
                'success': True,
                'message': '登录成功',
                'student_info': result['student_info']
            })
        else:
            return jsonify(result), 404
            
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'登录失败: {str(e)}'
        }), 500

@app.route('/api/chat', methods=['POST'])
@monitor_performance
def chat():
    """聊天接口 - 优化版本"""
    try:
        data = request.get_json()
        message = data.get('message', '').strip()
        
        if not message:
            return jsonify({
                'success': False,
                'message': '请输入消息'
            }), 400
        
        # 处理聊天消息（使用优化版本）
        response = ai_assistant.chat(message)
        
        if config.DEBUG_AI:
            web_count = sum(1 for a in response.get('recommendations', []) if a.get('source')=='web')
            print(f"[API] 返回推荐 total={len(response.get('recommendations', []))} web={web_count}")
        
        return jsonify({'success': True, 'response': response})
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'处理消息失败: {str(e)}'
        }), 500

@app.route('/api/video/<path:filename>')
def serve_video(filename):
    """提供视频文件服务"""
    try:
        # 构建视频文件路径
        video_path = os.path.join('动作库', filename)
        
        if os.path.exists(video_path):
            return send_file(video_path, mimetype='video/mp4')
        else:
            return jsonify({
                'success': False,
                'message': '视频文件不存在'
            }), 404
            
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'获取视频失败: {str(e)}'
        }), 500

@app.route('/api/student/<student_id>')
@monitor_performance
def get_student_info(student_id):
    """获取学生信息"""
    try:
        student_data = analyzer.get_student_data(student_id)
        if not student_data:
            return jsonify({
                'success': False,
                'message': '学生不存在'
            }), 404
        
        analysis = analyzer.analyze_physical_fitness(student_data)
        recommendations = analyzer.recommend_actions(analysis)
        
        return jsonify({
            'success': True,
            'student_info': {
                'id': student_data['学生编号'],
                'gender': student_data['性别'],
                'grade': analyzer.get_grade_level(student_data['年级编号']),
                'total_score': student_data['总分'],
                'total_level': student_data['总分等级']
            },
            'analysis': analysis,
            'recommendations': recommendations
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'获取学生信息失败: {str(e)}'
        }), 500

@app.route('/api/actions')
def get_actions():
    """获取所有动作列表"""
    try:
        actions = analyzer.action_df.to_dict('records')
        return jsonify({
            'success': True,
            'actions': actions
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'获取动作列表失败: {str(e)}'
        }), 500

@app.route('/api/training-plan', methods=['POST'])
@monitor_performance
def generate_training_plan():
    """生成个性化训练计划"""
    try:
        data = request.get_json()
        student_id = data.get('student_id')
        
        if not student_id:
            return jsonify({
                'success': False,
                'message': '请提供学生编号'
            }), 400
        
        # 获取学生数据和分析结果
        student_data = analyzer.get_student_data(student_id)
        if not student_data:
            return jsonify({
                'success': False,
                'message': '学生不存在'
            }), 404
        
        analysis = analyzer.analyze_physical_fitness(student_data)
        recommendations = analyzer.recommend_actions(analysis)
        
        # 生成训练计划
        training_plan = ai_assistant.ai_model.generate_training_plan(analysis, recommendations)
        
        return jsonify({
            'success': True,
            'training_plan': training_plan,
            'analysis': analysis,
            'recommendations': recommendations
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'生成训练计划失败: {str(e)}'
        }), 500

@app.route('/api/health-report/<student_id>')
@monitor_performance
def get_health_report(student_id):
    """获取学生健康报告"""
    try:
        if config.DEBUG_AI:
            print(f"[HEALTH] 请求 student_id={student_id}")
        
        # 获取学生数据
        student_data = analyzer.get_student_data(student_id)
        if not student_data:
            if config.DEBUG_AI:
                print(f"[HEALTH] 未找到学生: {student_id}")
            return jsonify({
                'success': False,
                'message': '学生不存在'
            }), 404
        
        # 计算排名
        rankings = analyzer.calculate_rankings(student_id)
        
        # 计算健康评分
        health_info = analyzer.get_health_score(student_data)
        
        # 获取体测分析
        analysis = analyzer.analyze_physical_fitness(student_data)
        
        # 生成健康报告（去除BMI字段）
        health_report = {
            'student_info': {
                'id': student_data['学生编号'],
                'gender': student_data['性别'],
                'grade': analyzer.get_grade_level(student_data['年级编号']),
                'class': student_data.get('班级', '未知')
            },
            'health_score': health_info['health_score'],
            'health_level': health_info['health_level'],
            'rankings': rankings,
            'analysis': analysis,
            'improvement': {
                'score_change': 5,  # 模拟比上次提高5分
                'trend': 'up'
            }
        }
        
        if config.DEBUG_AI:
            print(f"[HEALTH] 返回 OK 分数={health_report['health_score']}")
        
        return jsonify({
            'success': True,
            'health_report': health_report
        })
        
    except Exception as e:
        if config.DEBUG_AI:
            import traceback; traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'获取健康报告失败: {str(e)}'
        }), 500

@app.route('/api/suggestions', methods=['POST'])
@monitor_performance
def generate_suggestions():
    """生成AI联想问题"""
    try:
        data = request.get_json()
        user_query = data.get('query', '').strip()
        
        if not user_query:
            return jsonify({
                'success': False,
                'message': '请输入查询内容'
            }), 400
        
        # 获取当前学生的分析结果
        if not ai_assistant.current_student_id:
            return jsonify({
                'success': False,
                'message': '请先登录学生'
            }), 400
        
        # 生成联想问题（使用优化版本）
        suggestions = ai_assistant.ai_model.generate_related_questions(
            user_query,
            ai_assistant.current_analysis,
            ai_assistant.conversation_history
        )
        
        return jsonify({
            'success': True,
            'suggestions': suggestions
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'生成联想问题失败: {str(e)}'
        }), 500

@app.route('/api/performance', methods=['GET'])
def get_performance_info():
    """获取性能信息"""
    try:
        return jsonify({
            'success': True,
            'performance': {
                'config': {
                    'enable_web_search': config.ENABLE_WEB_SEARCH,
                    'enable_cache': config.ENABLE_CACHE,
                    'enable_streaming': config.ENABLE_STREAMING,
                    'enable_ai_suggestions': config.ENABLE_AI_SUGGESTIONS,
                    'max_recommendations': config.MAX_RECOMMENDATIONS,
                    'ai_model_timeout': config.AI_MODEL_TIMEOUT,
                    'web_search_timeout': config.WEB_SEARCH_TIMEOUT
                },
                'cache_info': {
                    'cache_size': len(ai_assistant._recommendation_cache),
                    'max_cache_size': config.MAX_CACHE_SIZE
                }
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'获取性能信息失败: {str(e)}'
        }), 500

def get_local_ip():
    """获取本机IP地址"""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "127.0.0.1"

if __name__ == '__main__':
    # 创建templates目录
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)

    # 获取环境变量配置
    debug_mode = os.getenv('DEBUG', 'True').lower() == 'true'
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 8005))

    print(f"🚀 启动优化服务器...")
    print(f"📱 本地访问: http://localhost:{port}")
    print(f"🌐 外网访问: http://{get_local_ip()}:{port}")
    print(f"🛑 按 Ctrl+C 停止服务器")

    app.run(debug=debug_mode, host=host, port=port)
