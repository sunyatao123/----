#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI健康助手配置文件
"""

import os

class Config:
    """基础配置"""
    # Flask配置
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    DEBUG = False
    
    # 服务器配置
    HOST = os.environ.get('HOST') or '0.0.0.0'
    PORT = int(os.environ.get('PORT') or 8005)
    
    # AI配置
    TAVILY_API_KEY = os.environ.get('TAVILY_API_KEY') or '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'
    
    # 数据文件路径
    STUDENT_DATA_FILE = '学生数据.xlsx'
    ACTION_DATA_FILE = '动作库列表.xlsx'
    ACTION_VIDEO_DIR = '动作库'

class DevelopmentConfig(Config):
    """开发环境配置"""
    DEBUG = True
    HOST = '127.0.0.1'

class ProductionConfig(Config):
    """生产环境配置"""
    DEBUG = False
    HOST = '0.0.0.0'
    # 生产环境建议使用更安全的密钥
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'production-secret-key-please-change'

class TestingConfig(Config):
    """测试环境配置"""
    TESTING = True
    DEBUG = True

# 配置字典
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}
