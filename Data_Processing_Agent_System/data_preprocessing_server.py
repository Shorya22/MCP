from mcp.server.fastmcp import FastMCP
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

mcp = FastMCP("data_preprocessing")

@mcp.tool()
async def missing_handler(file_path: str, strategy: str = "mean") -> str:
    df = pd.read_csv(file_path)
    for col in df.select_dtypes(include=['number']).columns:
        if strategy == "mean":
            df[col] = df[col].fillna(df[col].mean())
        elif strategy == "median":
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(0)
    
    output_path = "cleaned_missing.csv"
    df.to_csv(output_path, index=False)
    return output_path

@mcp.tool()
def normalize(file_path: str) -> str:
    """Scales numerical columns using MinMaxScaler."""
    df = pd.read_csv(file_path)
    scaler = MinMaxScaler()
    df[df.select_dtypes(include="number").columns] = scaler.fit_transform(df.select_dtypes(include="number"))
    output_path = "normalized.csv"
    df.to_csv(output_path, index=False)
    return output_path

@mcp.tool()
def drop_columns(file_path: str, columns_to_drop: list) -> str:
    """Drops specified columns from dataset."""
    df = pd.read_csv(file_path)
    df.drop(columns=columns_to_drop, inplace=True, errors='ignore')
    output_path = "selected_features.csv"
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    mcp.run(transport="stdio")