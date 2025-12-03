from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, validator, Field
from typing import Optional
from model import UserClassificationModel
import pandas as pd
import logging
from datetime import datetime
import uvicorn
import traceback

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 初始化 FastAPI
app = FastAPI(
    title="User Classification API",
    description="API for predicting user classifications",
    version="2.0.0"
)

# 初始化模型
model = UserClassificationModel()
try:
    model.load_model()
    logger.info("模型加载成功")
except Exception as e:
    logger.error(f"模型加载失败: {e}")
    raise


class UserInput(BaseModel):
    userNo: int = Field(..., gt=0, description="用户编号,必须为正整数")
    registerTime: str = Field(..., description="注册时间,格式: YYYY-MM-DD HH:MM:SS")
    lastLoginTime: str = Field(..., description="最后登录时间,格式: YYYY-MM-DD HH:MM:SS")
    creditLimit: float = Field(..., ge=0, description="信用额度,必须非负")
    loanAmount: float = Field(..., ge=0, description="贷款金额,必须非负")
    age: int = Field(..., ge=18, le=100, description="年龄,范围: 18-100")
    education: str = Field(..., description="教育程度")
    incomeRange: str = Field(..., description="收入范围")
    isMember: bool = Field(..., description="是否会员")
    isRenewal: bool = Field(..., description="是否续费")
    accountStatus: str = Field(..., description="账户状态")
    successfulLoans: int = Field(..., ge=0, description="成功贷款次数,必须非负")
    workOrderCount: float = Field(..., ge=0, description="工单数量,必须非负")
    recentChatCount: int = Field(..., ge=0, description="近期聊天次数,必须非负")
    maritalStatus: str = Field(..., description="婚姻状况")
    occupation: str = Field(..., description="职业")
    isBlacklisted: bool = Field(..., description="是否被拉黑")
    overdueLoanCount: float = Field(..., ge=0, description="逾期贷款次数,必须非负")
    normalLoanCount: float = Field(..., ge=0, description="正常贷款次数,必须非负")

    @validator('registerTime', 'lastLoginTime')
    def validate_datetime(cls, v):
        """验证日期时间格式"""
        try:
            datetime.strptime(v, "%Y-%m-%d %H:%M:%S")
            return v
        except ValueError:
            raise ValueError("日期时间格式必须为: YYYY-MM-DD HH:MM:SS")

    @validator('lastLoginTime')
    def validate_login_after_register(cls, v, values):
        """验证最后登录时间必须晚于或等于注册时间"""
        if 'registerTime' in values:
            try:
                register_dt = datetime.strptime(values['registerTime'], "%Y-%m-%d %H:%M:%S")
                login_dt = datetime.strptime(v, "%Y-%m-%d %H:%M:%S")
                if login_dt < register_dt:
                    raise ValueError("最后登录时间不能早于注册时间")
            except ValueError as e:
                raise ValueError(f"时间验证失败: {str(e)}")
        return v

    @validator('overdueLoanCount')
    def validate_overdue_count(cls, v, values):
        """验证逾期贷款数不超过成功贷款数"""
        if 'successfulLoans' in values:
            if v > values['successfulLoans']:
                raise ValueError(f"逾期贷款数({v})不能超过成功贷款数({values['successfulLoans']})")
        return v

    @validator('education')
    def validate_education(cls, v):
        """验证教育程度在合法范围内"""
        valid_educations = ['初中及以下', '高中/中专/技校', '专科', '本科', '硕士', '博士', '未知']
        if v not in valid_educations:
            logger.warning(f"未知的教育程度: {v}, 将使用'未知'")
            return '未知'
        return v

    @validator('accountStatus')
    def validate_account_status(cls, v):
        """验证账户状态"""
        valid_statuses = ['正常', '冻结', '注销', '未知']
        if v not in valid_statuses:
            logger.warning(f"未知的账户状态: {v}, 将使用'正常'")
            return '正常'
        return v

    class Config:
        schema_extra = {
            "example": {
                "userNo": 12345,
                "registerTime": "2023-01-01 10:00:00",
                "lastLoginTime": "2024-01-01 15:30:00",
                "creditLimit": 10000.0,
                "loanAmount": 5000.0,
                "age": 30,
                "education": "本科",
                "incomeRange": "6000~10000",
                "isMember": True,
                "isRenewal": False,
                "accountStatus": "正常",
                "successfulLoans": 2,
                "workOrderCount": 1.0,
                "recentChatCount": 5,
                "maritalStatus": "已婚",
                "occupation": "公司员工",
                "isBlacklisted": False,
                "overdueLoanCount": 0.0,
                "normalLoanCount": 2.0
            }
        }


class PredictionResponse(BaseModel):
    userNo: int
    label: int
    confidence: float = Field(..., description="预测置信度(0-1)")
    message: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    userNo: Optional[int] = None


@app.post("/ai/recommend/question-list", response_model=PredictionResponse)
async def predict(user_data: UserInput):
    """
    用户分类预测接口

    Args:
        user_data: 用户输入数据

    Returns:
        PredictionResponse: 预测结果,包含标签和置信度

    Raises:
        HTTPException: 当预测失败时抛出
    """
    try:
        # 转换为DataFrame
        user_dict = user_data.dict()
        logger.info(f"收到预测请求 - 用户编号: {user_data.userNo}")

        df = pd.DataFrame([user_dict])

        # 准备特征
        try:
            X = model.prepare_features(df, is_training=False)
        except Exception as e:
            logger.error(f"特征准备失败: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(
                status_code=400,
                detail=f"特征准备失败: {str(e)}"
            )

        # 预测
        try:
            label = int(model.predict(X)[0])
            proba = model.predict_proba(X)[0]
            confidence = float(max(proba))  # 最大概率值作为置信度

            logger.info(f"预测成功 - 用户: {user_data.userNo}, 标签: {label}, 置信度: {confidence:.4f}")

            response = PredictionResponse(
                userNo=user_data.userNo,
                label=label,
                confidence=confidence,
                message="success"
            )
            return response

        except ValueError as e:
            logger.error(f"预测错误 - {str(e)}")
            raise HTTPException(
                status_code=500,
                detail=f"模型预测失败: {str(e)}"
            )
        except Exception as e:
            logger.error(f"未知预测错误: {str(e)}")
            logger.error(traceback.format_exc())
            raise HTTPException(
                status_code=500,
                detail=f"预测过程中发生未知错误: {str(e)}"
            )

    except HTTPException:
        # 重新抛出 HTTPException
        raise
    except Exception as e:
        # 捕获所有其他异常
        logger.error(f"请求处理失败: {str(e)}")
        logger.error(f"错误详情: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail=f"请求处理失败: {str(e)}"
        )


@app.get("/health")
async def health_check():
    """健康检查接口"""
    try:
        # 检查模型是否已加载
        if not hasattr(model.model, 'classes_'):
            return {
                "status": "unhealthy",
                "reason": "模型未正确加载"
            }

        return {
            "status": "healthy",
            "model_loaded": True,
            "model_classes": model.model.classes_.tolist()
        }
    except Exception as e:
        logger.error(f"健康检查失败: {e}")
        return {
            "status": "unhealthy",
            "reason": str(e)
        }


@app.get("/model/info")
async def model_info():
    """获取模型信息"""
    try:
        if not hasattr(model.model, 'classes_'):
            raise HTTPException(
                status_code=500,
                detail="模型未正确加载"
            )

        return {
            "model_type": type(model.model).__name__,
            "n_estimators": model.model.n_estimators,
            "max_depth": model.model.max_depth,
            "classes": model.model.classes_.tolist(),
            "n_features": model.model.n_features_in_,
            "categorical_features": model.categorical_features,
            "numerical_features": model.numerical_features,
            "boolean_features": model.boolean_features
        }
    except Exception as e:
        logger.error(f"获取模型信息失败: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"获取模型信息失败: {str(e)}"
        )


@app.on_event("startup")
async def startup_event():
    logger.info("=" * 80)
    logger.info("用户分类服务启动中...")
    logger.info("=" * 80)
    logger.info(f"模型类型: {type(model.model).__name__}")
    logger.info(f"支持的类别: {model.model.classes_.tolist()}")
    logger.info("服务启动完成!")
    logger.info("=" * 80)


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("用户分类服务关闭中...")


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        workers=1
    )
